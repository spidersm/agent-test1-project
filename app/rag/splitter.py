# 文件：app/rag/splitter.py
"""结构感知切分。

职责：
    把步骤 2.1 的 ParsedDocument 切成带出处信息的 Chunk：
    先按页码与标题路径分组，再按长度切分并保留 15% overlap。

边界：
    不做 embedding、不写 Qdrant、不做权限过滤；
    不改变 2.1 的解析结果，只读取 ParsedDocument。

依赖：
    langchain-text-splitters；app.rag.models。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Final

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.rag.models import BlockKind, ParsedDocument

# 切分参数。bge-small-zh-v1.5 的上下文上限是 512 token；
# 中文接近 1 字 1 token，400 字留出标题前缀与特殊 token 的余量。
# overlap 60 / 400 = 15%，落在总纲要求的 10%–15% 区间。
CHUNK_SIZE: Final[int] = 400
CHUNK_OVERLAP: Final[int] = 60

# 优先按段落、换行、中文句末标点切，最后才退到字符级；
# keep_separator=True 让标点留在前一块中，避免语义被切断后丢失。
_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", "。", "！", "？", "；", ".", " ", "")


@dataclass(frozen=True, slots=True)
class Chunk:
    """待入库的文本块。

    Attributes:
        text: 最终用于编码与入库的文本，包含标题路径前缀。
        chunk_hash: 最终 text 的 SHA-256；标题变化也会改变哈希。
        page: 1-based 页码，来自原块。
        heading_path: 标题路径，来自原块。
        chunk_index: 文档内顺序号，从 0 开始。
    """

    text: str
    chunk_hash: str
    page: int
    heading_path: tuple[str, ...]
    chunk_index: int


def split_document(document: ParsedDocument) -> list[Chunk]:
    """把一份解析结果切成结构感知的块。

    参数：
        document: 步骤 2.1 输出的 ParsedDocument；blocks 非空。

    返回：
        按原文档顺序排列的 Chunk 列表；只有标题没有正文时返回空列表。

    规则：
        - 标题块只用来确定 section 边界，不单独成为 chunk；标题路径会作为
          前缀写入 chunk.text，避免丢上下文；
        - 相邻且 page、heading_path 相同的正文块合并后再切长度；
        - 长度切分只在 section 内进行，不跨页、不跨标题；
        - 每个 chunk 的哈希由最终 text 计算，内容或标题变化都会产生新哈希。

    副作用：
        无，纯函数；相同输入得到相同输出。
    """

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=list(_SEPARATORS),  # 切分优先级列表
        keep_separator=True,  # 切分时保留分隔符本身
    )
    chunks: list[Chunk] = []
    buffer: list[str] = []
    current_page: int | None = None
    current_heading: tuple[str, ...] = ()

    for block in document.blocks:
        if block.kind is BlockKind.HEADING:
            if buffer and current_page is not None:
                _append_section_chunks(chunks, buffer, current_page, current_heading, splitter)
                buffer = []
            continue

        if buffer and (block.page != current_page or block.heading_path != current_heading):
            # buffer 非空说明上一段 section 已设置 current_page；assert 帮 mypy 收窄
            assert current_page is not None
            _append_section_chunks(chunks, buffer, current_page, current_heading, splitter)
            buffer = []

        if not buffer:
            current_page = block.page
            current_heading = block.heading_path
        buffer.append(block.text)

    if buffer and current_page is not None:
        _append_section_chunks(chunks, buffer, current_page, current_heading, splitter)

    return chunks


def _append_section_chunks(
    chunks: list[Chunk],
    texts: list[str],
    page: int,
    heading_path: tuple[str, ...],
    splitter: RecursiveCharacterTextSplitter,
) -> None:
    """把一个 section 的正文块切成长度受控的 chunk 并追加到结果。

    参数：
        chunks: 结果列表，原地追加。
        texts: 同一 section 内的块文本，按原文顺序。
        page: 该 section 的页码；section 不跨页。
        heading_path: 该 section 的标题路径。
        splitter: 已配置好的长度切分器。

    返回：
        无。

    副作用：
        原地修改 chunks；每个 chunk 的 chunk_index 取当前 chunks 长度。
    """

    content = "\n\n".join(texts)
    for piece in splitter.split_text(content):
        body = piece.strip()
        if not body:
            continue
        text = _attach_heading(heading_path, body)
        chunks.append(
            Chunk(
                text=text,
                chunk_hash=_hash_text(text),
                page=page,
                heading_path=heading_path,
                chunk_index=len(chunks),
            )
        )


def _attach_heading(heading_path: tuple[str, ...], content: str) -> str:
    """给 chunk 正文加标题路径前缀。

    参数：
        heading_path: 从顶层到当前节的标题路径；可为空元组。
        content: 切分后的正文，非空。

    返回：
        有标题时形如 "一级 > 二级\n\n正文"；无标题时原样返回正文。
    """

    if not heading_path:
        return content
    return f"{' > '.join(heading_path)}\n\n{content}"


def _hash_text(text: str) -> str:
    """计算 chunk 文本的 SHA-256。

    参数：
        text: 最终 chunk 文本（含标题前缀）。

    返回：
        64 位小写十六进制哈希。
    """

    return hashlib.sha256(text.encode("utf-8")).hexdigest()
