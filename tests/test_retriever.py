# 文件：tests/test_retriever.py
"""步骤 2.4 检索与重排的测试。

用内存 Qdrant、假编码器、假重排器与假改写器，不访问网络、不下载模型。
覆盖：
    权限/文档/来源/时间过滤、按内容哈希去重、重排改序与 Top-K、阈值拒答、
    sigmoid 数值稳定、查询改写（有历史才改写、失败降级）、上下文预算截断、
    参数校验。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from decimal import Decimal
from typing import Any

import pytest
from qdrant_client import AsyncQdrantClient

from app.core.errors import ServiceDegradedError
from app.llm.client import ChatResult
from app.llm.keyring import KeyPurpose
from app.llm.usage import TokenUsage
from app.rag.indexer import PUBLIC_OWNER_ID, Indexer
from app.rag.models import (
    BlockKind,
    DocumentBlock,
    DocumentMeta,
    ParsedDocument,
    SourceFormat,
)
from app.rag.reranker import RerankHit, _sigmoid
from app.rag.retriever import (
    LLMQueryRewriter,
    RetrievalFilter,
    Retriever,
)
from app.schemas.chat import ChatMessage, ChatRole


def _vector(text: str, dimension: int = 512) -> list[float]:
    """按字符位置累加构造确定性向量。

    参数：
        text: 任意文本。
        dimension: 向量维度，默认 512。

    返回：
        浮点向量；文本越相似，余弦相似度越高。
    """

    vector = [0.0] * dimension
    for char in text:
        vector[ord(char) % dimension] += 1.0
    return vector


class _FakeEmbedder:
    """实现 Embedder 协议的确定性编码器，记录每次查询编码的文本。"""

    def __init__(self, dimension: int = 512) -> None:
        """创建假编码器。

        参数：
            dimension: 假向量维度，默认 512。
        """

        self._dimension = dimension
        self.query_calls: list[str] = []

    @property
    def dimension(self) -> int:
        """返回假向量维度。"""

        return self._dimension

    async def warmup(self) -> None:
        """假实现无需预热。"""

        return None

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """返回与输入一一对应的确定性向量。

        参数：
            texts: 待编码文本序列。

        返回：
            与输入等长的向量列表。
        """

        return [_vector(text, self._dimension) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """记录查询文本并返回确定性向量。

        参数：
            query: 查询文本。

        返回：
            查询向量。
        """

        self.query_calls.append(query)
        return _vector(query, self._dimension)


class _FakeReranker:
    """按子串命中标记给分的假重排器，记录每次调用的查询、候选与 top_k。"""

    def __init__(
        self,
        scores: dict[str, float] | None = None,
        *,
        default: float = 0.5,
    ) -> None:
        """创建假重排器。

        参数：
            scores: 标记子串 → 分数；片段包含该子串时取对应分数（按插入顺序首个命中）。
            default: 没有命中任何标记时的分数。
        """

        self._scores = scores or {}
        self._default = default
        self.calls: list[tuple[str, list[str], int]] = []

    async def warmup(self) -> None:
        """假实现无需预热。"""

        return None

    async def rerank(self, query: str, documents: Sequence[str], *, top_k: int) -> list[RerankHit]:
        """按标记给每个候选打分并返回降序 Top-K。

        参数：
            query: 查询文本，仅记录。
            documents: 候选片段。
            top_k: 返回条数。

        返回：
            按分数降序、同分按下标升序的 RerankHit 列表。
        """

        docs = list(documents)
        self.calls.append((query, docs, top_k))
        hits: list[RerankHit] = []
        for index, doc in enumerate(docs):
            score = self._default
            for marker, value in self._scores.items():
                if marker in doc:
                    score = value
                    break
            hits.append(RerankHit(index=index, score=score))
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits[:top_k]


class _FakeRewriter:
    """记录调用并返回预置改写结果的假改写器。"""

    def __init__(self, rewritten: str) -> None:
        """创建假改写器。

        参数：
            rewritten: 固定返回的改写结果。
        """

        self.rewritten = rewritten
        self.calls: list[tuple[str, list[ChatMessage]]] = []

    async def rewrite(self, query: str, *, history: Sequence[ChatMessage] = ()) -> str:
        """记录查询与历史并返回预置结果。

        参数：
            query: 原始问题。
            history: 对话历史。

        返回：
            预置的改写结果。
        """

        self.calls.append((query, list(history)))
        return self.rewritten


class _FakeLLMClient:
    """模拟 DeepSeekClient.chat 的假客户端：可返回固定 JSON，也可抛异常。"""

    def __init__(
        self,
        *,
        content: str = '{"rewritten_query": "改写后的问题"}',
        error: Exception | None = None,
    ) -> None:
        """创建假客户端。

        参数：
            content: 返回给模型的 JSON 文本。
            error: 非 None 时 chat 直接抛出该异常。
        """

        self.content = content
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        purpose: KeyPurpose = KeyPurpose.ONLINE,
        temperature: float = 0.2,
        response_format: dict[str, str] | None = None,
    ) -> ChatResult:
        """记录调用并返回固定结果或抛异常。

        参数：
            messages: 模型消息列表。
            purpose: Key 用途。
            temperature: 采样温度。
            response_format: 响应格式。

        返回：
            固定的 ChatResult。

        异常：
            Exception: 构造时传入的 error。
        """

        self.calls.append(
            {
                "messages": list(messages),
                "purpose": purpose,
                "temperature": temperature,
                "response_format": response_format,
            }
        )
        if self.error is not None:
            raise self.error
        return ChatResult(
            content=self.content,
            model="deepseek-flash",
            key_alias="dev",
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
            cost_cny=Decimal("0"),
            latency_ms=1,
        )


# @pytest.fixture：pytest 装饰器，把异步生成器注册为用例级 fixture；
# 执行时机：每个用例前创建内存 Qdrant，用例结束后关闭，避免用例之间共享数据。
@pytest.fixture
async def qdrant_client() -> AsyncIterator[AsyncQdrantClient]:
    """提供每个用例独立的内存 Qdrant 客户端。"""

    client = AsyncQdrantClient(":memory:")
    try:
        yield client
    finally:
        await client.close()


def _document(
    doc_id: str,
    title: str,
    sections: Sequence[tuple[str, str]],
    *,
    source: str | None = None,
) -> ParsedDocument:
    """构造含若干小节的 Markdown 解析结果。

    参数：
        doc_id: 文档 ID。
        title: 文档标题，同时作为一级标题。
        sections: (小节标题, 正文) 列表。
        source: 原始文件名；默认 "{doc_id}.md"。

    返回：
        ParsedDocument，blocks 至少包含标题块，每个小节有标题块与正文块。
    """

    blocks: list[DocumentBlock] = [
        DocumentBlock(text=title, page=1, kind=BlockKind.HEADING, heading_path=(title,))
    ]
    for heading, body in sections:
        blocks.append(
            DocumentBlock(
                text=heading,
                page=1,
                kind=BlockKind.HEADING,
                heading_path=(title, heading),
            )
        )
        blocks.append(DocumentBlock(text=body, page=1, heading_path=(title, heading)))
    return ParsedDocument(
        meta=DocumentMeta(
            doc_id=doc_id,
            title=title,
            source=source or f"{doc_id}.md",
            version="1",
        ),
        source_format=SourceFormat.MARKDOWN,
        blocks=tuple(blocks),
    )


def _make_retriever(
    client: AsyncQdrantClient,
    embedder: _FakeEmbedder,
    reranker: _FakeReranker,
    *,
    collection_name: str,
    recall_top_k: int = 20,
    rerank_top_k: int = 5,
    relevance_threshold: float = 0.3,
    rewriter: _FakeRewriter | None = None,
) -> Retriever:
    """按测试需要组装检索器，默认参数与线上配置一致。"""

    return Retriever(
        client,
        embedder,
        reranker,
        collection_name=collection_name,
        recall_top_k=recall_top_k,
        rerank_top_k=rerank_top_k,
        relevance_threshold=relevance_threshold,
        rewriter=rewriter,
    )


async def test_visibility_filter_keeps_own_and_public_documents(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """权限过滤：alice 能看到自己和 public 的文档，看不到 bob 的。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_visibility")
    for doc_id, owner in (("pub", PUBLIC_OWNER_ID), ("alice", "alice"), ("bob", "bob")):
        await indexer.index_document(
            _document(doc_id, f"{doc_id}手册", [("年假", "年假规定正文")]),
            owner_id=owner,
        )
    retriever = _make_retriever(qdrant_client, embedder, reranker, collection_name="t_visibility")

    alice_result = await retriever.retrieve("年假", owner_id="alice")
    assert {chunk.doc_id for chunk in alice_result.chunks} == {"pub", "alice"}

    carol_result = await retriever.retrieve("年假", owner_id="carol")
    assert {chunk.doc_id for chunk in carol_result.chunks} == {"pub"}


async def test_doc_ids_and_sources_filters(qdrant_client: AsyncQdrantClient) -> None:
    """文档与来源过滤：只返回命中过滤条件的文档。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_doc_filter")
    await indexer.index_document(_document("a", "甲手册", [("年假", "年假正文")], source="a.md"))
    await indexer.index_document(_document("b", "乙手册", [("年假", "年假正文")], source="b.md"))
    retriever = _make_retriever(qdrant_client, embedder, reranker, collection_name="t_doc_filter")

    by_doc = await retriever.retrieve(
        "年假", owner_id="demo", filters=RetrievalFilter(doc_ids=("a",))
    )
    assert {chunk.doc_id for chunk in by_doc.chunks} == {"a"}

    by_source = await retriever.retrieve(
        "年假", owner_id="demo", filters=RetrievalFilter(sources=("b.md",))
    )
    assert {chunk.doc_id for chunk in by_source.chunks} == {"b"}


async def test_time_range_filter_requires_updated_at(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """时间过滤：只命中带 updated_at 且在范围内的文档；未写时间戳的点被排除。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_time")
    await indexer.index_document(
        _document("old", "旧手册", [("年假", "年假正文")]), updated_at=1000
    )
    await indexer.index_document(
        _document("new", "新手册", [("年假", "年假正文")]), updated_at=2000
    )
    await indexer.index_document(_document("undated", "无时间手册", [("年假", "年假正文")]))
    retriever = _make_retriever(qdrant_client, embedder, reranker, collection_name="t_time")

    after = await retriever.retrieve(
        "年假", owner_id="demo", filters=RetrievalFilter(updated_after=1500)
    )
    assert {chunk.doc_id for chunk in after.chunks} == {"new"}

    before = await retriever.retrieve(
        "年假", owner_id="demo", filters=RetrievalFilter(updated_before=1500)
    )
    assert {chunk.doc_id for chunk in before.chunks} == {"old"}

    window = await retriever.retrieve(
        "年假",
        owner_id="demo",
        filters=RetrievalFilter(updated_after=1000, updated_before=2000),
    )
    assert {chunk.doc_id for chunk in window.chunks} == {"old", "new"}


async def test_dedupe_by_chunk_hash_keeps_one_candidate(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """去重：两个文档里内容完全相同的块只保留一条候选，只送去重排一次。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_dedupe")
    # 标题、小节标题、正文都相同：chunk.text 一致，chunk_hash 相同，只是 doc_id 不同
    for doc_id in ("d1", "d2"):
        await indexer.index_document(_document(doc_id, "相同手册", [("年假", "年假正文完全相同")]))
    retriever = _make_retriever(qdrant_client, embedder, reranker, collection_name="t_dedupe")

    result = await retriever.retrieve("年假", owner_id="demo")
    assert len(result.candidates) == 1
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0][1]) == 1


async def test_rerank_reorders_candidates_and_respects_top_k(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """重排：向量召回按相似度排序，重排后按重排分改序并截断 Top-K。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker({"乙": 0.9, "甲": 0.6, "丙": 0.1}, default=0.2)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_rerank")
    await indexer.index_document(_document("a", "甲手册", [("条款", "甲 甲 甲 甲 年假")]))
    await indexer.index_document(_document("b", "乙手册", [("条款", "乙 乙 年假")]))
    await indexer.index_document(_document("c", "丙手册", [("条款", "丙 丙 年假")]))
    retriever = _make_retriever(
        qdrant_client,
        embedder,
        reranker,
        collection_name="t_rerank",
        recall_top_k=3,
        rerank_top_k=2,
        relevance_threshold=0.3,
    )

    result = await retriever.retrieve("甲 年假", owner_id="demo")

    assert len(result.candidates) == 3
    # 召回阶段 a 与查询字符重叠最多，排第一；重排后 b 的分数更高，排第一
    assert result.candidates[0].doc_id == "a"
    vector_scores = [chunk.vector_score for chunk in result.candidates]
    assert vector_scores == sorted(vector_scores, reverse=True)
    assert [chunk.doc_id for chunk in result.ranked] == ["b", "a"]
    assert [chunk.doc_id for chunk in result.chunks] == ["b", "a"]
    assert reranker.calls[0][2] == 2


async def test_below_threshold_returns_empty_chunks_but_keeps_ranked(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """阈值：全部低于阈值时 chunks 为空（无相关内容），ranked 仍保留供排障。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.2)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_threshold")
    await indexer.index_document(_document("a", "甲手册", [("年假", "年假正文")]))
    retriever = _make_retriever(
        qdrant_client,
        embedder,
        reranker,
        collection_name="t_threshold",
        relevance_threshold=0.3,
    )

    result = await retriever.retrieve("年假", owner_id="demo")
    assert result.chunks == ()
    assert len(result.candidates) == 1
    assert len(result.ranked) == 1
    assert result.ranked[0].rerank_score == pytest.approx(0.2)


def test_sigmoid_maps_logits_to_probability_without_overflow() -> None:
    """sigmoid：0 对应 0.5，极端值不溢出并截断到开区间。"""

    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert _sigmoid(2.0) > _sigmoid(1.0)
    assert _sigmoid(1000.0) == pytest.approx(1.0 - 1e-6)
    assert _sigmoid(-1000.0) == pytest.approx(1e-6)


async def test_query_rewrite_uses_rewritten_query_for_embedding_and_rerank(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """改写：有历史时用改写后的问题编码与重排；无历史时原句直查且不调用改写器。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_rewrite")
    await indexer.index_document(_document("a", "年假手册", [("年假", "10 年以上年假 15 天")]))
    rewriter = _FakeRewriter("10 年以上年假天数")
    retriever = _make_retriever(
        qdrant_client, embedder, reranker, collection_name="t_rewrite", rewriter=rewriter
    )
    history = [ChatMessage(role=ChatRole.USER, content="年假怎么算")]

    rewritten = await retriever.retrieve("那 10 年以上呢", owner_id="demo", history=history)
    assert rewritten.query == "10 年以上年假天数"
    assert rewriter.calls == [("那 10 年以上呢", history)]
    assert embedder.query_calls == ["10 年以上年假天数"]
    assert reranker.calls[0][0] == "10 年以上年假天数"

    await retriever.retrieve("年假", owner_id="demo")
    assert len(rewriter.calls) == 1
    assert embedder.query_calls[-1] == "年假"


async def test_llm_query_rewriter_skips_without_history_and_falls_back_on_error() -> None:
    """LLM 改写器：无历史不调用模型；上游失败退回原问题；正常时返回改写结果。"""

    ok_client = _FakeLLMClient(content='{"rewritten_query": "独立问题"}')
    rewriter = LLMQueryRewriter(ok_client, purpose=KeyPurpose.BATCH)  # type: ignore[arg-type]

    assert await rewriter.rewrite("  年假怎么算  ") == "年假怎么算"
    assert ok_client.calls == []

    history = [ChatMessage(role=ChatRole.USER, content="年假怎么算")]
    assert await rewriter.rewrite("那 10 年呢", history=history) == "独立问题"
    assert ok_client.calls[0]["purpose"] is KeyPurpose.BATCH
    assert ok_client.calls[0]["messages"][0]["role"] == "system"

    failing = LLMQueryRewriter(
        _FakeLLMClient(error=ServiceDegradedError("上游不可用")),  # type: ignore[arg-type]
        purpose=KeyPurpose.BATCH,
    )
    assert await failing.rewrite("那 10 年呢", history=history) == "那 10 年呢"

    with pytest.raises(ValueError):
        await rewriter.rewrite("   ")


async def test_max_context_chars_keeps_top_prefix(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """上下文预算：预算只够第一条时，chunks 只保留排名最高的那一条。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker(default=0.9)
    indexer = Indexer(qdrant_client, embedder, collection_name="t_budget")
    await indexer.index_document(
        _document("a", "年假手册", [("第一节", "年假" * 20), ("第二节", "年假" * 40)])
    )
    retriever = _make_retriever(qdrant_client, embedder, reranker, collection_name="t_budget")

    unbounded = await retriever.retrieve("年假", owner_id="demo")
    assert len(unbounded.ranked) == 2
    budget = len(unbounded.ranked[0].text)

    bounded = await retriever.retrieve("年假", owner_id="demo", max_context_chars=budget)
    assert bounded.chunks == unbounded.ranked[:1]


async def test_retriever_and_filter_reject_invalid_arguments(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """参数校验：构造参数、过滤条件、检索参数非法时在调用点抛 ValueError。"""

    embedder = _FakeEmbedder()
    reranker = _FakeReranker()
    with pytest.raises(ValueError):
        _make_retriever(qdrant_client, embedder, reranker, collection_name="t_bad", recall_top_k=0)
    with pytest.raises(ValueError):
        _make_retriever(
            qdrant_client,
            embedder,
            reranker,
            collection_name="t_bad",
            recall_top_k=2,
            rerank_top_k=3,
        )
    with pytest.raises(ValueError):
        _make_retriever(
            qdrant_client,
            embedder,
            reranker,
            collection_name="t_bad",
            relevance_threshold=1.0,
        )
    with pytest.raises(ValueError):
        _make_retriever(qdrant_client, embedder, reranker, collection_name="   ")
    with pytest.raises(ValueError):
        RetrievalFilter(doc_ids=())
    with pytest.raises(ValueError):
        RetrievalFilter(sources=("  ",))
    with pytest.raises(ValueError):
        RetrievalFilter(updated_after=10, updated_before=5)

    retriever = _make_retriever(
        qdrant_client, embedder, reranker, collection_name="t_bad", recall_top_k=2, rerank_top_k=1
    )
    with pytest.raises(ValueError):
        await retriever.retrieve("   ", owner_id="demo")
    with pytest.raises(ValueError):
        await retriever.retrieve("年假", owner_id="   ")
    with pytest.raises(ValueError):
        await retriever.retrieve("年假", owner_id="demo", max_context_chars=0)
