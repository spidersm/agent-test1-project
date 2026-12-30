# 文件：tests/test_usage.py
"""用量持久化与查询接口的测试。

用 SQLite + aiosqlite 跑在内存里，验证：
1. 写入与按用户/按天聚合；
2. 唯一约束（同一用户同一 request_id）；
3. /v1/usage/me 只返回当前用户数据，并带 Bearer 保护。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import StaticPool
from tests.helpers import bearer_headers

from app.llm.usage import TokenUsage
from app.llm.usage_store import UsageStore
from app.main import create_app
from app.models import Base


@pytest.fixture
async def usage_store() -> AsyncIterator[UsageStore]:
    """创建内存 SQLite 引擎、建表，并交给用例一个 UsageStore。"""

    engine: AsyncEngine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    try:
        yield UsageStore(engine)
    finally:
        await engine.dispose()


async def _record(
    store: UsageStore,
    *,
    user_id: str,
    request_id: str,
    cost: Decimal,
) -> None:
    """写入一条固定形态的用量。"""

    await store.record(
        user_id=user_id,
        request_id=request_id,
        session_id="sess-test-0001",
        model="deepseek-flash",
        key_alias="online",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cache_hit_tokens=2),
        cost_cny=cost,
        ttft_ms=100,
        stream_duration_ms=50,
        latency_ms=180,
        content_chars=20,
        reasoning_chars=4,
    )


async def test_record_and_daily_summary(usage_store: UsageStore) -> None:
    """两次记录按 token 和成本相加；昨天的查询返回全零。"""

    await _record(
        usage_store,
        user_id="alice",
        request_id="req_usage_0001",
        cost=Decimal("0.012345"),
    )
    await _record(
        usage_store,
        user_id="alice",
        request_id="req_usage_0002",
        cost=Decimal("0.001000"),
    )
    await _record(
        usage_store,
        user_id="bob",
        request_id="req_usage_0003",
        cost=Decimal("0.100000"),
    )

    today = datetime.now(UTC).date()
    summary = await usage_store.daily_summary("alice", day=today)
    assert summary.requests == 2
    assert summary.prompt_tokens == 20
    assert summary.completion_tokens == 10
    assert summary.cache_hit_tokens == 4
    assert summary.total_tokens == 30
    assert summary.cost_cny == Decimal("0.013345")

    old = await usage_store.daily_summary("alice", day=today - timedelta(days=1))
    assert old.requests == 0
    assert old.cost_cny == Decimal("0.000000")


async def test_duplicate_user_request_is_rejected(usage_store: UsageStore) -> None:
    """同一用户同一 request_id 的第二次写入应触发唯一约束。"""

    await _record(
        usage_store,
        user_id="alice",
        request_id="req_duplicate_01",
        cost=Decimal("0.001"),
    )

    with pytest.raises(IntegrityError):
        await _record(
            usage_store,
            user_id="alice",
            request_id="req_duplicate_01",
            cost=Decimal("0.002"),
        )


async def test_usage_endpoint_is_authenticated_and_user_scoped(usage_store: UsageStore) -> None:
    """/v1/usage/me 需要 Bearer，且只聚合自己 sub 的数据。"""

    app = create_app()
    app.state.usage_store = usage_store
    demo_headers = bearer_headers(app)
    await _record(
        usage_store,
        user_id="demo",
        request_id="req_demo_0001",
        cost=Decimal("0.005000"),
    )
    await _record(
        usage_store,
        user_id="other",
        request_id="req_other_0001",
        cost=Decimal("0.900000"),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unauthorized = await client.get("/v1/usage/me")
        authorized = await client.get("/v1/usage/me", headers=demo_headers)

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
    body = authorized.json()
    assert body["requests"] == 1
    assert body["prompt_tokens"] == 10
    assert body["completion_tokens"] == 5
    assert body["total_tokens"] == 15
    assert body["cost_cny"] == "0.005000"
