# 文件：tests/test_rate_limit.py
"""滑动窗口限流的测试。

覆盖：
1. 窗口内允许到上限，超出拒绝并返回 Retry-After；
2. 不同用户互不影响；
3. 窗口滑过后旧请求不再占配额；
4. 接到聊天路由后，超限返回 429 而不是进入模型调用。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import fakeredis.aioredis
import httpx
from tests.helpers import bearer_headers

from app.llm.stream import StreamChunk
from app.llm.usage import TokenUsage
from app.main import create_app
from app.resilience.rate_limit import SlidingWindowRateLimiter


def _redis() -> fakeredis.aioredis.FakeRedis:
    """进程内 Redis；支持 Lua 时需要 fakeredis[lua]。"""

    return fakeredis.aioredis.FakeRedis(decode_responses=True)


async def test_allows_up_to_limit_then_denies() -> None:
    """同一用户在窗口内只能通过 limit 次。"""

    limiter = SlidingWindowRateLimiter(_redis(), limit=2, window_s=60)

    assert (await limiter.check("u1", "req_rate_0001")).allowed is True
    assert (await limiter.check("u1", "req_rate_0002")).allowed is True
    denied = await limiter.check("u1", "req_rate_0003")

    assert denied.allowed is False
    assert 1 <= denied.retry_after_s <= 60


async def test_users_are_isolated() -> None:
    """用户 A 打满窗口，不影响用户 B。"""

    limiter = SlidingWindowRateLimiter(_redis(), limit=1, window_s=60)

    assert (await limiter.check("alice", "req_alice_0001")).allowed is True
    assert (await limiter.check("alice", "req_alice_0002")).allowed is False
    assert (await limiter.check("bob", "req_bob_0001")).allowed is True


async def test_window_rolls_forward() -> None:
    """窗口滑过后，最早的请求不再占用配额。"""

    limiter = SlidingWindowRateLimiter(_redis(), limit=1, window_s=0.2)

    assert (await limiter.check("u1", "req_window_0001")).allowed is True
    assert (await limiter.check("u1", "req_window_0002")).allowed is False

    await asyncio.sleep(0.3)

    assert (await limiter.check("u1", "req_window_0003")).allowed is True


class _FakeLLM:
    """只实现流式接口的假客户端。"""

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: object = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[StreamChunk, None]:
        """返回一小段回答。"""

        yield StreamChunk(delta="ok", model="deepseek-flash", key_alias="dev")
        yield StreamChunk(
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
            model="deepseek-flash",
            key_alias="dev",
        )


async def test_chat_route_returns_429_with_retry_after() -> None:
    """路由层：第 2 次请求超限时返回 429，且在模型调用之前就拒绝。"""

    app = create_app()
    app.state.llm_client = _FakeLLM()
    app.state.rate_limiter = SlidingWindowRateLimiter(_redis(), limit=1, window_s=60)
    headers = bearer_headers(app)
    body = {"messages": [{"role": "user", "content": "hi"}]}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json=body,
            headers=headers,
        ) as first:
            assert first.status_code == 200
            # 必须把流消费完，生成器才会完成
            async for _ in first.aiter_lines():
                pass

        second = await client.post("/v1/chat/stream", json=body, headers=headers)

    assert second.status_code == 429
    assert second.json()["error"]["code"] == "RATE_LIMITED"
    assert "Retry-After" in second.headers
    assert int(second.headers["Retry-After"]) >= 1
