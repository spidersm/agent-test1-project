# 文件：tests/test_project_b.py
"""阶段 2 · 项目 B 的接口与级联删除测试。

用假问答器 / 假索引器验证两条新接口，用内存 Qdrant + 假编码器验证 Indexer
的按文档级联删除；不访问网络、不下载模型、不需要 MySQL/Redis/Celery。
覆盖：
    POST /v1/kb/query（带引用、拒答、doc_ids 过滤、鉴权、参数校验、异常映射）、
    DELETE /v1/kb/documents/{doc_id}（删除计数、不存在返回 0、鉴权、异常映射）、
    Indexer.delete_document（只删目标文档、幂等、集合不存在不新建、空白参数拒绝）。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient, models
from tests.helpers import bearer_headers

from app.core.errors import ServiceDegradedError
from app.main import create_app
from app.rag.answer import AnswerFailure, AnswerResult
from app.rag.citation import NO_EVIDENCE_ANSWER, Citation
from app.rag.indexer import Indexer
from app.rag.models import (
    BlockKind,
    DocumentBlock,
    DocumentMeta,
    ParsedDocument,
    SourceFormat,
)
from app.rag.retriever import RetrievalFilter


def _ok_result() -> AnswerResult:
    """构造一条引用校验通过的回答结果。"""

    citation = Citation(
        index=1,
        doc_id="hr_leave",
        title="员工假勤管理办法",
        source="hr_leave.md",
        version="1",
        page=1,
        heading_path=("员工假勤管理办法", "年假标准"),
        chunk_hash="hash-1",
        text="员工假勤管理办法 > 年假标准\n\n年假按累计工作年限计算。",
    )
    return AnswerResult(
        answer="年假按累计工作年限计算[1]。",
        citations=(citation,),
        refused=False,
        failure=None,
        coverage=1.0,
    )


def _refusal_result() -> AnswerResult:
    """构造一条“检索为空”的标准拒答结果。"""

    return AnswerResult(
        answer=NO_EVIDENCE_ANSWER,
        citations=(),
        refused=True,
        failure=AnswerFailure.NO_RELEVANT_CHUNKS,
        coverage=0.0,
    )


class _FakeAnswerer:
    """记录调用参数并返回预置结果（或抛异常）的假问答器。"""

    def __init__(self, result: AnswerResult, *, error: Exception | None = None) -> None:
        """创建假问答器。

        参数:
            result: answer 固定返回的结果。
            error: 非 None 时 answer 直接抛出该异常。
        """

        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def answer(
        self,
        question: str,
        *,
        owner_id: str,
        filters: RetrievalFilter | None = None,
        history: Sequence[Any] = (),
    ) -> AnswerResult:
        """记录调用参数并返回预置结果或抛异常。

        参数:
            question: 用户问题。
            owner_id: 当前用户 ID。
            filters: 结构化过滤。
            history: 对话历史。

        返回:
            构造时传入的 AnswerResult。
        """

        self.calls.append(
            {
                "question": question,
                "owner_id": owner_id,
                "filters": filters,
                "history": list(history),
            }
        )
        if self.error is not None:
            raise self.error
        return self.result


class _FakeIndexer:
    """记录调用参数并返回预置删除数（或抛异常）的假索引器。"""

    def __init__(self, deleted: int = 0, *, error: Exception | None = None) -> None:
        """创建假索引器。

        参数:
            deleted: delete_document 固定返回的删除数。
            error: 非 None 时 delete_document 直接抛出该异常。
        """

        self.deleted = deleted
        self.error = error
        self.calls: list[str] = []

    async def delete_document(self, doc_id: str) -> int:
        """记录 doc_id 并返回预置删除数或抛异常。

        参数:
            doc_id: 待删除的文档 ID。

        返回:
            构造时传入的删除数。
        """

        self.calls.append(doc_id)
        if self.error is not None:
            raise self.error
        return self.deleted


@pytest.fixture
def kb_app() -> FastAPI:
    """创建不带生命周期的应用实例；用例里按需注入 app.state.rag_answerer/rag_indexer。"""

    return create_app()


async def test_query_returns_answer_with_citations_and_doc_filter(
    kb_app: FastAPI,
) -> None:
    """问答成功：返回回答、引用与校验字段，并把 doc_ids 作为 RetrievalFilter 传给问答器。"""

    answerer = _FakeAnswerer(_ok_result())
    kb_app.state.rag_answerer = answerer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/query",
            headers=headers,
            json={"question": "  年假怎么算？  ", "doc_ids": ["hr_leave"]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "年假按累计工作年限计算[1]。"
    assert body["refused"] is False
    assert body["failure"] is None
    assert body["coverage"] == pytest.approx(1.0)
    assert body["citations"] == [
        {
            "index": 1,
            "doc_id": "hr_leave",
            "title": "员工假勤管理办法",
            "source": "hr_leave.md",
            "version": "1",
            "page": 1,
            "heading_path": ["员工假勤管理办法", "年假标准"],
            "chunk_hash": "hash-1",
            "text": "员工假勤管理办法 > 年假标准\n\n年假按累计工作年限计算。",
        }
    ]
    assert len(answerer.calls) == 1
    call = answerer.calls[0]
    assert call["question"] == "年假怎么算？"
    assert call["owner_id"] == "demo"
    assert call["filters"] == RetrievalFilter(doc_ids=("hr_leave",))


async def test_query_without_doc_ids_passes_no_filter(kb_app: FastAPI) -> None:
    """拒答响应：refused/failure 原样返回、citations 为空；不传 doc_ids 时 filters 为 None。"""

    answerer = _FakeAnswerer(_refusal_result())
    kb_app.state.rag_answerer = answerer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/query", headers=headers, json={"question": "公司食堂几点开饭？"}
        )

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["failure"] == "no_relevant_chunks"
    assert body["answer"] == NO_EVIDENCE_ANSWER
    assert body["citations"] == []
    assert answerer.calls[0]["filters"] is None


async def test_query_requires_bearer_token(kb_app: FastAPI) -> None:
    """问答接口必须带 Bearer token，否则在依赖阶段返回 401。"""

    answerer = _FakeAnswerer(_ok_result())
    kb_app.state.rag_answerer = answerer
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/kb/query", json={"question": "年假怎么算？"})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"
    assert answerer.calls == []


async def test_query_rejects_invalid_payloads(kb_app: FastAPI) -> None:
    """参数校验：空白问题、空白 doc_ids、空 doc_ids、客户端越权传 owner_id 都是 400。"""

    answerer = _FakeAnswerer(_ok_result())
    kb_app.state.rag_answerer = answerer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        blank_question = await client.post(
            "/v1/kb/query", headers=headers, json={"question": "   "}
        )
        blank_doc_id = await client.post(
            "/v1/kb/query",
            headers=headers,
            json={"question": "年假怎么算？", "doc_ids": ["  "]},
        )
        empty_doc_ids = await client.post(
            "/v1/kb/query",
            headers=headers,
            json={"question": "年假怎么算？", "doc_ids": []},
        )
        owner_override = await client.post(
            "/v1/kb/query",
            headers=headers,
            json={"question": "年假怎么算？", "owner_id": "other"},
        )

    for response in (blank_question, blank_doc_id, empty_doc_ids, owner_override):
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_ARGUMENT"
    assert answerer.calls == []


async def test_query_maps_unexpected_error_to_503(kb_app: FastAPI) -> None:
    """问答器抛非 AppError 异常时转统一 503，不把内部堆栈暴露给用户。"""

    answerer = _FakeAnswerer(_ok_result(), error=RuntimeError("qdrant down"))
    kb_app.state.rag_answerer = answerer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/query", headers=headers, json={"question": "年假怎么算？"}
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_DEGRADED"
    assert "qdrant" not in response.json()["error"]["message"]


async def test_query_propagates_app_error(kb_app: FastAPI) -> None:
    """问答器抛 AppError 时原样上抛，由全局处理器转成统一错误结构与状态码。"""

    answerer = _FakeAnswerer(_ok_result(), error=ServiceDegradedError("模型服务暂不可用"))
    kb_app.state.rag_answerer = answerer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/query", headers=headers, json={"question": "年假怎么算？"}
        )

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "SERVICE_DEGRADED"
    assert "模型服务暂不可用" in body["error"]["message"]


async def test_delete_document_returns_deleted_count(kb_app: FastAPI) -> None:
    """删除文档：返回 doc_id 与实际删除块数，并把 doc_id 传给索引器。"""

    indexer = _FakeIndexer(deleted=3)
    kb_app.state.rag_indexer = indexer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/v1/kb/documents/hr_leave", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"doc_id": "hr_leave", "deleted_chunks": 3}
    assert indexer.calls == ["hr_leave"]


async def test_delete_document_missing_returns_zero(kb_app: FastAPI) -> None:
    """删除不存在的文档：幂等返回 200 与 deleted_chunks=0。"""

    indexer = _FakeIndexer(deleted=0)
    kb_app.state.rag_indexer = indexer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/v1/kb/documents/not-exist", headers=headers)

    assert response.status_code == 200
    assert response.json() == {"doc_id": "not-exist", "deleted_chunks": 0}


async def test_delete_document_requires_bearer_token(kb_app: FastAPI) -> None:
    """删除接口必须带 Bearer token。"""

    indexer = _FakeIndexer(deleted=1)
    kb_app.state.rag_indexer = indexer
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/v1/kb/documents/hr_leave")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"
    assert indexer.calls == []


async def test_delete_document_rejects_blank_doc_id(kb_app: FastAPI) -> None:
    """doc_id 只剩空白时返回 400，不调用索引器。"""

    indexer = _FakeIndexer(deleted=1)
    kb_app.state.rag_indexer = indexer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/v1/kb/documents/%20%20", headers=headers)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_ARGUMENT"
    assert indexer.calls == []


async def test_delete_document_maps_qdrant_error_to_503(kb_app: FastAPI) -> None:
    """索引器抛异常时转统一 503，不暴露内部错误。"""

    indexer = _FakeIndexer(deleted=1, error=RuntimeError("qdrant timeout"))
    kb_app.state.rag_indexer = indexer
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.delete("/v1/kb/documents/hr_leave", headers=headers)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_DEGRADED"
    assert "qdrant" not in response.json()["error"]["message"]


def _vector(text: str, dimension: int = 512) -> list[float]:
    """生成确定性假向量，供内存 Qdrant 索引使用。"""

    seed = sum(ord(char) for char in text) % 997
    return [float((seed + index) % 997) / 997.0 for index in range(dimension)]


class _FakeEmbedder:
    """实现 Embedder 协议的最小假编码器。"""

    def __init__(self, dimension: int = 512) -> None:
        """创建假编码器。

        参数:
            dimension: 假向量维度。
        """

        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """返回假向量维度。"""

        return self._dimension

    async def warmup(self) -> None:
        """假实现无需预热。"""

        return None

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """返回与输入一一对应的确定性向量。"""

        return [_vector(text, self._dimension) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """返回查询的确定性向量。"""

        return _vector(query, self._dimension)


def _document(doc_id: str, title: str, sections: Sequence[tuple[str, str]]) -> ParsedDocument:
    """构造含若干小节的 Markdown 解析结果，供 Indexer 入库测试使用。"""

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
        meta=DocumentMeta(doc_id=doc_id, title=title, source=f"{doc_id}.md", version="1"),
        source_format=SourceFormat.MARKDOWN,
        blocks=tuple(blocks),
    )


async def _scroll_doc(
    client: AsyncQdrantClient, collection_name: str, doc_id: str
) -> list[models.Record]:
    """按 doc_id 读取集合里的点，用于断言删除结果。"""

    records, _ = await client.scroll(
        collection_name=collection_name,
        scroll_filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        ),
        limit=100,
        with_payload=False,
        with_vectors=False,
    )
    return list(records)


async def test_indexer_delete_document_removes_only_target_doc() -> None:
    """级联删除：只删目标文档全部点并返回数量；其他文档不受影响；重复删除返回 0。"""

    client = AsyncQdrantClient(":memory:")
    try:
        indexer = Indexer(client, _FakeEmbedder(), collection_name="t_delete")
        await indexer.index_document(
            _document("a", "甲手册", [("第一节", "甲第一段"), ("第二节", "甲第二段")])
        )
        await indexer.index_document(_document("b", "乙手册", [("第一节", "乙第一段")]))

        deleted = await indexer.delete_document("a")

        assert deleted == 2
        assert await _scroll_doc(client, "t_delete", "a") == []
        assert len(await _scroll_doc(client, "t_delete", "b")) == 1
        assert await indexer.delete_document("a") == 0
    finally:
        await client.close()


async def test_indexer_delete_document_missing_collection_returns_zero() -> None:
    """集合不存在时返回 0，且不能为了删除反而新建空集合。"""

    client = AsyncQdrantClient(":memory:")
    try:
        indexer = Indexer(client, _FakeEmbedder(), collection_name="never_created")

        assert await indexer.delete_document("missing") == 0
        assert await client.collection_exists("never_created") is False
    finally:
        await client.close()


async def test_indexer_delete_document_rejects_blank_doc_id() -> None:
    """空白 doc_id 是调用方参数错误，抛出 ValueError。"""

    client = AsyncQdrantClient(":memory:")
    try:
        indexer = Indexer(client, _FakeEmbedder(), collection_name="t_blank")

        with pytest.raises(ValueError):
            await indexer.delete_document("   ")
    finally:
        await client.close()
