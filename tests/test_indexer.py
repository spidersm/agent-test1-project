# 文件：tests/test_indexer.py
"""步骤 2.2 幂等入库的集成测试。

用内存 Qdrant 与假编码器，不访问网络、不下载模型。覆盖：
    首次入库、重复导入幂等、局部更新只重编码变化块、元数据更新只改 payload、
    删除章节后清理失效点、向量维度不一致时拒绝启动。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

import pytest
from qdrant_client import AsyncQdrantClient, models

from app.rag.indexer import Indexer
from app.rag.models import (
    BlockKind,
    DocumentBlock,
    DocumentMeta,
    ParsedDocument,
    SourceFormat,
)


def _vector(text: str, dimension: int) -> list[float]:
    """生成指定维度的确定性假向量。

    参数：
        text: 任意文本。
        dimension: 向量维度。

    返回：
        浮点向量。
    """

    seed = sum(ord(char) for char in text) % 997
    return [float((seed + index) % 997) / 997.0 for index in range(dimension)]


class _FakeEmbedder:
    """实现 Embedder 协议的确定性编码器，记录每次送入的文本。"""

    def __init__(self, dimension: int = 512) -> None:
        """创建假编码器。

        参数：
            dimension: 假向量维度；默认 512。
        """

        self._dimension = dimension
        self.passage_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    @property
    def dimension(self) -> int:
        """返回假向量维度。"""

        return self._dimension

    async def warmup(self) -> None:
        """假实现无需预热。"""

        return None

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """记录文档编码调用并返回确定性向量。

        参数：
            texts: 待编码文本序列。

        返回：
            与输入一一对应的假向量。
        """

        batch = list(texts)
        self.passage_calls.append(batch)
        return [_vector(text, self._dimension) for text in batch]

    async def embed_query(self, query: str) -> list[float]:
        """记录查询编码调用并返回确定性向量。

        参数：
            query: 查询文本。

        返回：
            假查询向量。
        """

        self.query_calls.append(query)
        return _vector(query, self._dimension)


def _make_document(
    *,
    annual_text: str = "年假按累计工作年限计算。",
    reimburse_text: str = "报销需在费用发生后 30 天内提交。",
    include_reimburse: bool = True,
    title: str = "员工手册",
    version: str = "1",
) -> ParsedDocument:
    """构造含一到两个章节的测试文档。

    参数：
        annual_text: 年假章节正文。
        reimburse_text: 报销章节正文。
        include_reimburse: 是否包含报销章节；用于测试章节删除。
        title: 文档标题，用于测试 payload 更新。
        version: 文档版本，用于测试 payload 更新。

    返回：
        ParsedDocument；至少包含年假章节。
    """

    blocks: list[DocumentBlock] = [
        DocumentBlock(
            text="员工手册",
            page=1,
            kind=BlockKind.HEADING,
            heading_path=("员工手册",),
        ),
        DocumentBlock(
            text="年假",
            page=1,
            kind=BlockKind.HEADING,
            heading_path=("员工手册", "年假"),
        ),
        DocumentBlock(
            text=annual_text,
            page=1,
            heading_path=("员工手册", "年假"),
        ),
    ]
    if include_reimburse:
        blocks.extend(
            [
                DocumentBlock(
                    text="报销",
                    page=1,
                    kind=BlockKind.HEADING,
                    heading_path=("员工手册", "报销"),
                ),
                DocumentBlock(
                    text=reimburse_text,
                    page=1,
                    heading_path=("员工手册", "报销"),
                ),
            ]
        )
    return ParsedDocument(
        meta=DocumentMeta(
            doc_id="doc-1",
            title=title,
            source="handbook.md",
            version=version,
        ),
        source_format=SourceFormat.MARKDOWN,
        blocks=tuple(blocks),
    )


async def _point_count(client: AsyncQdrantClient, collection_name: str) -> int:
    """返回集合的精确点数。

    参数：
        client: 内存 Qdrant 客户端。
        collection_name: 集合名。

    返回：
        点数量。
    """

    result = await client.count(collection_name=collection_name, exact=True)
    return result.count


async def _all_payloads(client: AsyncQdrantClient, collection_name: str) -> list[dict[str, object]]:
    """读取测试集合中所有点的 payload。

    参数：
        client: 内存 Qdrant 客户端。
        collection_name: 集合名。

    返回：
        每个点的 payload 字典列表。
    """

    records, _ = await client.scroll(
        collection_name=collection_name,
        limit=100,
        with_payload=True,
        with_vectors=False,
    )
    return [dict(record.payload or {}) for record in records]


# @pytest.fixture：pytest 装饰器，把异步生成器注册为 fixture；
# 执行时机：每个用例前创建内存 Qdrant，用例结束后关闭。
@pytest.fixture
async def qdrant_client() -> AsyncIterator[AsyncQdrantClient]:
    """为每个用例提供独立的内存 Qdrant 客户端。

    参数：
        无（pytest 注入）。

    返回：
        异步生成器，yield 一个 AsyncQdrantClient。

    副作用：
        用例结束后关闭客户端。
    """

    client = AsyncQdrantClient(":memory:")
    yield client
    await client.close()


async def test_first_import_writes_chunks_and_payload(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """首次入库：写两个点，payload 完整，编码只调用一次。"""

    embedder = _FakeEmbedder()
    indexer = Indexer(qdrant_client, embedder, collection_name="test_rag")
    document = _make_document()

    result = await indexer.index_document(document)

    assert result.doc_id == "doc-1"
    assert result.total_chunks == 2
    assert result.embedded_chunks == 2
    assert result.upserted_chunks == 2
    assert result.payload_updated_chunks == 0
    assert result.deleted_chunks == 0
    assert result.unchanged_chunks == 0
    assert result.embed_seconds >= 0.0
    assert await _point_count(qdrant_client, "test_rag") == 2
    info = await qdrant_client.get_collection("test_rag")
    vectors = info.config.params.vectors
    assert isinstance(vectors, models.VectorParams)
    assert vectors.size == 512
    assert vectors.distance is models.Distance.COSINE
    assert len(embedder.passage_calls) == 1
    assert len(embedder.passage_calls[0]) == 2

    payloads = await _all_payloads(qdrant_client, "test_rag")
    assert {payload["doc_id"] for payload in payloads} == {"doc-1"}
    assert all(payload["page"] == 1 for payload in payloads)
    assert any(payload["heading_path"] == ["员工手册", "年假"] for payload in payloads)
    assert any(str(payload["text"]).startswith("员工手册 > 年假") for payload in payloads)
    assert all(len(str(payload["chunk_hash"])) == 64 for payload in payloads)


async def test_reimport_same_document_is_idempotent(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """重复导入同一文档：点数不变，不重新编码，不写入。"""

    embedder = _FakeEmbedder()
    indexer = Indexer(qdrant_client, embedder, collection_name="test_rag")
    document = _make_document()

    await indexer.index_document(document)
    second = await indexer.index_document(document)

    assert second.total_chunks == 2
    assert second.embedded_chunks == 0
    assert second.upserted_chunks == 0
    assert second.payload_updated_chunks == 0
    assert second.deleted_chunks == 0
    assert second.unchanged_chunks == 2
    assert await _point_count(qdrant_client, "test_rag") == 2
    assert len(embedder.passage_calls) == 1


async def test_changed_section_only_reembeds_changed_chunk(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """只改一个章节：只编码一个块，删旧点写新点，另一章节点复用。"""

    embedder = _FakeEmbedder()
    indexer = Indexer(qdrant_client, embedder, collection_name="test_rag")

    await indexer.index_document(_make_document())
    result = await indexer.index_document(
        _make_document(annual_text="年假按累计工作年限计算，满 10 年有 10 天。")
    )

    assert result.total_chunks == 2
    assert result.embedded_chunks == 1
    assert result.upserted_chunks == 1
    assert result.deleted_chunks == 1
    assert result.payload_updated_chunks == 0
    assert result.unchanged_chunks == 1
    assert len(embedder.passage_calls) == 2
    assert len(embedder.passage_calls[1]) == 1
    assert "满 10 年有 10 天" in embedder.passage_calls[1][0]
    assert await _point_count(qdrant_client, "test_rag") == 2

    payloads = await _all_payloads(qdrant_client, "test_rag")
    annual_payloads = [
        payload for payload in payloads if payload["heading_path"] == ["员工手册", "年假"]
    ]
    assert len(annual_payloads) == 1
    assert "满 10 年有 10 天" in str(annual_payloads[0]["text"])


async def test_metadata_only_change_updates_payload_without_reembedding(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """标题和版本变化但正文不变：只更新 payload，不重新编码。"""

    embedder = _FakeEmbedder()
    indexer = Indexer(qdrant_client, embedder, collection_name="test_rag")

    await indexer.index_document(_make_document(title="员工手册", version="1"))
    result = await indexer.index_document(_make_document(title="员工手册（2026 版）", version="2"))

    assert result.embedded_chunks == 0
    assert result.upserted_chunks == 0
    assert result.payload_updated_chunks == 2
    assert result.deleted_chunks == 0
    assert result.unchanged_chunks == 0
    assert len(embedder.passage_calls) == 1

    payloads = await _all_payloads(qdrant_client, "test_rag")
    assert {payload["title"] for payload in payloads} == {"员工手册（2026 版）"}
    assert {payload["version"] for payload in payloads} == {"2"}


async def test_removed_section_deletes_stale_chunks(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """删除章节后重导：旧点被删除，剩余块复用。"""

    embedder = _FakeEmbedder()
    indexer = Indexer(qdrant_client, embedder, collection_name="test_rag")

    await indexer.index_document(_make_document(include_reimburse=True))
    result = await indexer.index_document(_make_document(include_reimburse=False))

    assert result.total_chunks == 1
    assert result.embedded_chunks == 0
    assert result.upserted_chunks == 0
    assert result.deleted_chunks == 1
    assert result.unchanged_chunks == 1
    assert await _point_count(qdrant_client, "test_rag") == 1


async def test_dimension_mismatch_is_rejected(
    qdrant_client: AsyncQdrantClient,
) -> None:
    """已存在集合的维度与编码器不一致时必须失败。"""

    first = Indexer(qdrant_client, _FakeEmbedder(dimension=4), collection_name="dim_check")
    await first.ensure_collection()

    second = Indexer(qdrant_client, _FakeEmbedder(dimension=8), collection_name="dim_check")
    with pytest.raises(ValueError, match="向量维度"):
        await second.ensure_collection()
