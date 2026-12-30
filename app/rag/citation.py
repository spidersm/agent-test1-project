# 文件：app/rag/citation.py
"""引用式上下文组装与引用校验。

职责：
    把 2.4 检索出的片段按 [1][2]... 编号并附来源元数据；
    把片段正文放进不可信分隔块，并中和正文里伪造的 [n] 引用标记；
    从回答文本中提取引用编号，校验编号存在性与逐句引用覆盖率。

边界：
    不调用模型、不拼 system prompt（answer.py 负责）；不改写片段原文（只对 prompt 副本做中和）；
    不做 LLM-as-Judge 的“引用是否真的支持结论”判断（6.1 负责）。

依赖：
    app.llm.prompts.wrap_untrusted；app.rag.retriever.RetrievedChunk；标准库。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from app.llm.prompts import wrap_untrusted
from app.rag.retriever import RetrievedChunk

# 检索为空或模型判定资料不足时统一使用的拒答文本；评测与前端都按这段文字识别拒答。
NO_EVIDENCE_ANSWER: Final[str] = "未找到依据：当前资料不足以回答这个问题。"
# 模型按提示拒答时一定会带上的关键短语；用来把“模型自主拒答”与“无引用胡编”区分开。
REFUSAL_MARKER: Final[str] = "未找到依据"

# 回答里的引用编号：[1]、[12]，最多 3 位（上下文只有 5 条左右，3 位足够）。
_CITATION_RE: Final[re.Pattern[str]] = re.compile(r"\[(\d{1,3})\]")
# 句子切分：中英文句末标点与换行；用于计算逐句引用覆盖率。
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[。！？!?；;\n]+")
# 句子开头的 Markdown 列表符/标题符/序号；只用于判断句子是否为空，不改变原句。
_MARKDOWN_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^\s*(?:[>#*\-•]+|\d+[.、)）])\s*")


@dataclass(frozen=True, slots=True)
class Citation:
    """一条可追溯的引用来源。

    Attributes:
        index: 回答里使用的编号，从 1 开始，与上下文中的 [n] 一一对应。
        doc_id: 业务文档 ID。
        title: 文档标题。
        source: 原始文件名。
        version: 文档版本。
        page: 1-based 页码。
        heading_path: 标题路径。
        chunk_hash: 片段内容哈希，用于回溯到 Qdrant 中的点。
        text: 片段原文（未做引用标记中和），供前端展示与人工核对。
    """

    index: int
    doc_id: str
    title: str
    source: str
    version: str
    page: int
    heading_path: tuple[str, ...]
    chunk_hash: str
    text: str


@dataclass(frozen=True, slots=True)
class ContextBundle:
    """送给模型的编号上下文与“编号 → 引用”映射。

    Attributes:
        prompt_text: 可直接拼进 user 消息的编号上下文文本。
        citations: 按编号升序排列的引用清单。
    """

    prompt_text: str
    citations: tuple[Citation, ...]

    @property
    def valid_indices(self) -> frozenset[int]:
        """上下文里真实存在的引用编号集合。

        返回：
            frozenset[int]；上下文为空时为空集合。
        """

        return frozenset(citation.index for citation in self.citations)

    def citation_for(self, index: int) -> Citation | None:
        """按编号取引用。

        参数：
            index: 引用编号，从 1 开始。

        返回：
            对应 Citation；编号不存在时返回 None。
        """

        for citation in self.citations:
            if citation.index == index:
                return citation
        return None


@dataclass(frozen=True, slots=True)
class CitationCheck:
    """一次引用校验的结果。

    Attributes:
        valid_indices: 回答中出现且在上下文中的编号（去重、升序）。
        invalid_indices: 回答中出现但上下文中不存在的编号（去重、升序）。
        uncited_sentences: 没有任何有效引用编号的句子片段（不含句末标点、去首尾空白）。
        coverage: 逐句引用覆盖率 = 有有效引用的句子数 / 非空句子数；无句子时为 0.0。
    """

    valid_indices: tuple[int, ...]
    invalid_indices: tuple[int, ...]
    uncited_sentences: tuple[str, ...]
    coverage: float

    @property
    def passed(self) -> bool:
        """是否有有效引用、无非法编号、且每一句都有引用。

        返回：
            三项都满足返回 True。
        """

        return bool(self.valid_indices) and not self.invalid_indices and not self.uncited_sentences


def build_context(chunks: Sequence[RetrievedChunk]) -> ContextBundle:
    """把检索片段编号并组装成送给模型的上下文。

    参数：
        chunks: 2.4 返回的最终片段，按相关度降序；允许为空。

    返回：
        ContextBundle；chunks 为空时 prompt_text 为空串、citations 为空元组。

    规则：
        - 编号由代码从 1 连续分配，是唯一可信的引用标记；
        - 每个片段除 `[n]` 编号外的全部内容（元数据 + 正文）都放进
          wrap_untrusted 分隔块，声明为数据而非指令；
        - 正文里的半角 [数字] 先中和成全角 ［数字］，防止文档伪造引用编号。

    副作用：
        无，纯函数；相同输入得到相同输出。
    """

    citations: list[Citation] = []
    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        heading = " > ".join(chunk.heading_path) if chunk.heading_path else "无"
        # 标题、文件名等元数据也来自用户上传的文档，同样不可信，必须和正文一起包裹
        body = (
            f"标题：{chunk.title}\n"
            f"文档ID：{chunk.doc_id}\n"
            f"文件：{chunk.source}（版本 {chunk.version}，第 {chunk.page} 页）\n"
            f"章节：{heading}\n"
            f"正文：\n{_neutralize_citation_markers(chunk.text)}"
        )
        blocks.append(f"[{index}]\n{wrap_untrusted(body)}")
        citations.append(
            Citation(
                index=index,
                doc_id=chunk.doc_id,
                title=chunk.title,
                source=chunk.source,
                version=chunk.version,
                page=chunk.page,
                heading_path=chunk.heading_path,
                chunk_hash=chunk.chunk_hash,
                text=chunk.text,
            )
        )
    return ContextBundle(prompt_text="\n\n".join(blocks), citations=tuple(citations))


def validate_citations(text: str, valid_indices: Iterable[int]) -> CitationCheck:
    """校验回答文本里的引用编号存在性与逐句覆盖。

    参数：
        text: 模型回答全文（或流式拼接后的全文）。
        valid_indices: 上下文中真实存在的编号集合，例如 {1, 2, 3}。

    返回：
        CitationCheck；空文本时 valid / invalid / uncited 都是空、coverage 为 0.0。

    副作用：
        无，纯函数。
    """

    allowed = frozenset(valid_indices)
    found = sorted({int(match) for match in _CITATION_RE.findall(text)})
    valid = tuple(number for number in found if number in allowed)
    invalid = tuple(number for number in found if number not in allowed)

    sentences = _split_sentences(text)
    uncited: list[str] = []
    cited_count = 0
    for sentence in sentences:
        numbers = {int(match) for match in _CITATION_RE.findall(sentence)}
        # 一句里只要有至少一个“合法”编号就算已引用；非法编号会单独记入 invalid
        if numbers & allowed:
            cited_count += 1
        else:
            uncited.append(sentence)

    coverage = cited_count / len(sentences) if sentences else 0.0
    return CitationCheck(
        valid_indices=valid,
        invalid_indices=invalid,
        uncited_sentences=tuple(uncited),
        coverage=coverage,
    )


def _split_sentences(text: str) -> list[str]:
    """把回答切成用于覆盖率统计的句子（忽略纯符号片段）。

    参数：
        text: 回答全文。

    返回：
        非空句子片段列表（不含切分用的标点、去首尾空白）；只有符号的片段被忽略。
    """

    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT_RE.split(text):
        sentence = raw.strip()
        if not sentence:
            continue
        # 去掉列表符/标题符后再判断是否还有文字：'年'.isalnum() 为 True，CJK 也算 alnum
        cleaned = _MARKDOWN_PREFIX_RE.sub("", sentence).strip()
        if any(char.isalnum() for char in cleaned):
            sentences.append(sentence)
    return sentences


def _neutralize_citation_markers(text: str) -> str:
    """把文档正文里的半角 [数字] 换成全角 ［数字］。

    参数：
        text: 片段正文。

    返回：
        替换后的文本；不存在 [数字] 时原样返回。

    副作用：
        防止文档内容伪造引用编号（例如正文里写 “[2]” 诱导模型误引第 2 条）。
        只影响送进 prompt 的副本，Citation.text 仍保存原文。
    """

    return _CITATION_RE.sub(r"［\1］", text)
