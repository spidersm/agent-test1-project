# 文件：tests/test_breaker_permits.py
"""半开探测 permit 的回归测试。

覆盖本次审查发现的两条：
1. HALF_OPEN 中，预检 409 / 租约 429 之后 permit 被中性释放，不会耗尽名额；
2. 流被取消时只释放 permit，不把 CancelledError 计成上游失败。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import fakeredis.aioredis
import httpx
import pytest
from tests.helpers import bearer_headers

from app.api.routes.chat import event_stream
from app.llm.stream import StreamChunk
from app.llm.usage import TokenUsage
from app.main import create_app
from app.resilience.breaker import BreakerState, CircuitBreaker
from app.schemas.chat import ChatRequest


class FakeClock:
    """可手动推进的时钟。"""

    def __init__(self) -> None:
        """从 0 开始。"""

        self.now = 0.0

    def __call__(self) -> float:
        """返回当前时间。"""

        return self.now

    def advance(self, seconds: float) -> None:
        """推进时间。"""

        self.now += seconds


class FakeLLM:
    """只实现流式接口的假客户端。"""

    def __init__(self, delay_s: float = 0.0) -> None:
        """设置第一个 chunk 之前的延迟。"""

        self._delay_s = delay_s

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: object = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[StreamChunk, None]:
        """产出固定内容。"""

        if self._delay_s:
            await asyncio.sleep(self._delay_s)
        yield StreamChunk(delta="ok", model="deepseek-flash", key_alias="dev")
        yield StreamChunk(
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1),
            model="deepseek-flash",
            key_alias="dev",
        )


class _DenyLease:
    """一个永远拒绝的假租约管理器。"""

    renew_interval_s = 1.0

    async def acquire(self, user_id: str) -> bool:
        """拒绝所有请求。"""

        return False

    async def release(self, user_id: str) -> None:
        """没有真正占用，无需释放。"""

        return None


def _payload() -> dict[str, Any]:
    """构造最小合法聊天请求。"""

    return {"messages": [{"role": "user", "content": "hello"}]}


async def _trip(breaker: CircuitBreaker, clock: FakeClock) -> None:
    """把熔断器从 CLOSED 打开，并推进到冷却结束。"""

    bootstrap = await breaker.allow()
    assert bootstrap.allowed is True
    await bootstrap.fail()
    assert breaker.state is BreakerState.OPEN
    clock.advance(31)


def _make_breaker(clock: FakeClock) -> CircuitBreaker:
    """构造本次回归使用的熔断器。"""

    return CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        half_open_probes=3,
        clock=clock,
    )


async def test_conflict_releases_half_open_probe() -> None:
    """HALF_OPEN 中连续三次 409 CONFLICT 后，第四个请求仍能拿到探测名额。"""

    clock = FakeClock()
    breaker = _make_breaker(clock)
    await _trip(breaker, clock)

    app = create_app()
    app.state.breaker = breaker
    app.state.redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    app.state.llm_client = FakeLLM()

    for index in range(3):
        await app.state.redis.set(f"chat:user:demo:idem:req_conflict_{index}", "1")

    headers = bearer_headers(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for index in range(3):
            conflict = await client.post(
                "/v1/chat/stream",
                json=_payload(),
                headers={**headers, "X-Request-ID": f"req_conflict_{index}"},
            )
            assert conflict.status_code == 409

        assert breaker.snapshot()["half_open_used"] == 0

        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json=_payload(),
            headers=headers,
        ) as response:
            assert response.status_code == 200
            async for _ in response.aiter_lines():
                pass

    snapshot = breaker.snapshot()
    assert breaker.state is BreakerState.HALF_OPEN
    assert snapshot["half_open_used"] == 1
    assert snapshot["half_open_successes"] == 1


async def test_lease_denial_releases_half_open_probe() -> None:
    """HALF_OPEN 中连续三次租约 429 后，第四个请求不再被熔断器拦截。"""

    clock = FakeClock()
    breaker = _make_breaker(clock)
    await _trip(breaker, clock)

    app = create_app()
    app.state.breaker = breaker
    app.state.leases = _DenyLease()
    app.state.llm_client = FakeLLM()

    headers = bearer_headers(app)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for index in range(3):
            denied = await client.post(
                "/v1/chat/stream",
                json=_payload(),
                headers={**headers, "X-Request-ID": f"req_lease_{index}"},
            )
            assert denied.status_code == 429
            assert denied.json()["error"]["code"] == "TOO_MANY_STREAMS"

        assert breaker.snapshot()["half_open_used"] == 0

        # 让租约恢复正常，确认下一条请求能真正进入半开探测
        app.state.leases = None
        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json=_payload(),
            headers=headers,
        ) as response:
            assert response.status_code == 200
            async for _ in response.aiter_lines():
                pass

    assert breaker.state is BreakerState.HALF_OPEN
    assert breaker.snapshot()["half_open_successes"] == 1


async def test_cancelled_stream_releases_probe_without_counting_failure() -> None:
    """取消（客户端断开/任务取消）只释放名额，不让熔断器进入 OPEN。"""

    clock = FakeClock()
    breaker = _make_breaker(clock)
    await _trip(breaker, clock)

    probe = await breaker.allow()
    assert probe.allowed is True
    assert probe.probe is True
    assert breaker.state is BreakerState.HALF_OPEN

    fake = FakeLLM(delay_s=5.0)
    payload = ChatRequest.model_validate(_payload())

    async def consume() -> None:
        """消费事件流，模拟一个在线请求。"""

        generator = event_stream(
            fake,  # type: ignore[arg-type]
            payload,
            request_id="req_cancel_probe",
            model="deepseek-flash",
            breaker_permit=probe,
        )
        async for _ in generator:
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    snapshot = breaker.snapshot()
    assert breaker.state is BreakerState.HALF_OPEN
    assert snapshot["half_open_used"] == 0
    assert snapshot["half_open_successes"] == 0
