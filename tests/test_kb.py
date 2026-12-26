# 文件：tests/test_kb.py
"""步骤 2.3 知识库上传与进度接口的测试。

用内存 Redis、临时上传目录与假入队函数，验证：
    1. 上传立即返回 202 + task_id，并写入 pending 状态；
    2. 鉴权、扩展名、大小上限与入队失败的处理；
    3. 任务状态查询与 404；
    4. offpeak 参数把 ETA 传给 Celery。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis.aioredis
import httpx
import pytest
from anyio import Path as AsyncPath
from fastapi import FastAPI
from tests.helpers import bearer_headers

from app.api.routes import kb as kb_module
from app.main import create_app
from app.schemas.kb import IngestState
from app.workers.status import TaskStatusStore


def _recording_enqueue(calls: list[dict[str, Any]]) -> Callable[..., None]:
    """构造记录参数的假 Celery 入队函数。

    参数：
        calls: 用于收集每次调用 kwargs 的列表。

    返回：
        接受任意关键字参数并追加到 calls 的函数。
    """

    def enqueue(**kwargs: Any) -> None:
        """记录一次入队调用。"""

        calls.append(dict(kwargs))

    return enqueue


def _failing_enqueue(**_: Any) -> None:
    """模拟 Redis broker 不可用。"""

    raise RuntimeError("broker down")


def _fixed_eta(*, offpeak: bool, now: datetime) -> datetime | None:
    """测试用：忽略 now，固定返回优惠时段起点。"""

    if not offpeak:
        return None
    return datetime(2026, 1, 2, 0, 30, tzinfo=ZoneInfo("Asia/Shanghai"))


# @pytest.fixture：pytest 装饰器，注册 kb_app；
# 执行时机：每个用例前创建应用、内存 Redis 与临时上传目录，用例后关闭 Redis。
@pytest.fixture
async def kb_app(tmp_path: AsyncPath) -> AsyncIterator[FastAPI]:
    """创建带假 Redis 与临时上传目录的应用。

    参数：
        tmp_path: pytest 提供的临时目录。

    返回：
        异步生成器，yield 配置好的 FastAPI 实例。

    副作用：
        用例结束后关闭内存 Redis。
    """

    app = create_app()
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app.state.redis = redis
    app.state.settings = app.state.settings.model_copy(update={"kb_upload_dir": str(tmp_path)})
    yield app
    await redis.aclose()


async def test_upload_returns_202_and_pending_status(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """上传成功：202、立即 task_id、文件写入、状态 pending、入队参数正确。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    content = b"# title\n\nbody"
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("handbook.md", content, "text/markdown")},
            data={"doc_id": "doc-1", "version": "1", "title": "员工手册"},
        )

    assert response.status_code == 202
    body = response.json()
    assert body["doc_id"] == "doc-1"
    assert body["state"] == "pending"
    assert body["scheduled_for"] is None
    assert len(calls) == 1
    call = calls[0]
    assert call["task_id"] == body["task_id"]
    assert call["doc_id"] == "doc-1"
    assert call["version"] == "1"
    assert call["title"] == "员工手册"
    assert call["eta"] is None
    saved = AsyncPath(call["source_path"])
    assert await saved.read_bytes() == content

    store = TaskStatusStore(kb_app.state.redis, ttl_s=60)
    status = await store.get(body["task_id"])
    assert status is not None
    assert status.state is IngestState.PENDING


async def test_upload_rejects_unsupported_suffix(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不支持的文件类型直接 400，不入队、不落盘。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("notes.txt", b"hello", "text/plain")},
            data={"doc_id": "doc-1"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_ARGUMENT"
    assert calls == []
    upload_root = AsyncPath(kb_app.state.settings.kb_upload_dir)
    # assert await list(upload_root.iterdir()) == []
    assert [p async for p in upload_root.iterdir()] == []


async def test_upload_rejects_too_large_file(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """超过 KB_MAX_UPLOAD_BYTES 时拒绝并清理临时目录。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    kb_app.state.settings = kb_app.state.settings.model_copy(update={"kb_max_upload_bytes": 4})
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("big.md", b"0123456789", "text/markdown")},
            data={"doc_id": "doc-large"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_ARGUMENT"
    assert calls == []
    # assert list(AsyncPath(kb_app.state.settings.kb_upload_dir).iterdir()) == []
    assert [p async for p in AsyncPath(kb_app.state.settings.kb_upload_dir).iterdir()] == []


async def test_upload_offpeak_forwards_eta(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """offpeak=true 时，把错峰 ETA 传给 Celery 并返回到响应。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    monkeypatch.setattr(kb_module, "resolve_offpeak_eta", _fixed_eta)
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("handbook.md", b"# title\n", "text/markdown")},
            data={"doc_id": "doc-1", "offpeak": "true"},
        )

    assert response.status_code == 202
    assert calls[0]["eta"] is not None
    assert response.json()["scheduled_for"] is not None


async def test_status_endpoint_reports_done_and_missing(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """状态接口能读出 done；不存在的任务返回统一 404。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        upload = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("handbook.md", b"# title\n", "text/markdown")},
            data={"doc_id": "doc-1"},
        )
        task_id = upload.json()["task_id"]
        store = TaskStatusStore(kb_app.state.redis, ttl_s=60)
        await store.set_stage(task_id, "doc-1", IngestState.DONE, message="完成")
        response = await client.get(f"/v1/kb/tasks/{task_id}", headers=headers)
        missing = await client.get("/v1/kb/tasks/not-found-task", headers=headers)

    assert response.status_code == 200
    assert response.json()["state"] == "done"
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "NOT_FOUND"


async def test_upload_requires_bearer_token(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """没有 Bearer token 时在进入业务函数前返回 401。"""

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(kb_module, "_enqueue_ingest", _recording_enqueue(calls))
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            files={"file": ("handbook.md", b"# title\n", "text/markdown")},
            data={"doc_id": "doc-1"},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"
    assert calls == []


async def test_upload_enqueue_failure_returns_503(
    kb_app: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Celery 入队失败返回 503，并清理已落盘的文件。"""

    monkeypatch.setattr(kb_module, "_enqueue_ingest", _failing_enqueue)
    headers = bearer_headers(kb_app)
    transport = httpx.ASGITransport(app=kb_app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/kb/documents",
            headers=headers,
            files={"file": ("handbook.md", b"# title\n", "text/markdown")},
            data={"doc_id": "doc-1"},
        )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_DEGRADED"
    # assert list(AsyncPath(kb_app.state.settings.kb_upload_dir).iterdir()) == []
    assert [p async for p in AsyncPath(kb_app.state.settings.kb_upload_dir).iterdir()] == []
