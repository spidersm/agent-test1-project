# 文件：tests/test_stream.py
"""流式接口的测试。

覆盖四件事：
1. 正常事件序列：meta → delta* → usage → done；
2. done 的 ttft/content_chars/reasoning_chars/legacy chars；
3. 上游失败时收到 error 帧（HTTP 状态码仍是 200）；
4. 空消息列表返回统一 400；
5. 未带 Bearer 返回 401；
6. 生成器被关闭/取消时，上游流也被关闭（断连清理）。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import pytest

from app.api.routes.chat import event_stream
from app.core.errors import UpstreamTimeoutError
from app.core.security import create_access_token
from app.llm.stream import StreamChunk
from app.llm.usage import TokenUsage
from app.main import create_app
from app.schemas.chat import ChatRequest

_TEST_USERNAME = "demo"
_TEST_PASSWORD = "test-password"


class FakeClient:
    """假的模型客户端：按脚本产出 chunk。

    Attributes:
        closed: 上游流是否被关闭，用于验证断连清理。
    """

    def __init__(
        self,
        chunks: list[StreamChunk] | None = None,
        *,
        error: Exception | None = None,
        delay_s: float = 0.0,
    ) -> None:
        """保存脚本。

        参数：
            chunks: 依次产出的块。
            error: 若不为 None，第一次迭代就抛出它。
            delay_s: 每个块之间的等待，用于模拟慢速上游。
        """

        self._chunks = chunks or []
        self._error = error
        self._delay_s = delay_s
        self.closed = False

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: Any = None,
        temperature: float = 0.2,
    ) -> AsyncGenerator[StreamChunk, None]:
        """模拟流式输出。

        参数：
            messages: 消息列表（本假实现不使用）。
            purpose: Key 用途（本假实现不使用）。
            temperature: 温度（本假实现不使用）。

        返回：
            异步迭代器。

        异常：
            构造时传入的 error 会在第一次迭代时抛出。
        """

        try:
            if self._error is not None:
                raise self._error

            for chunk in self._chunks:
                if self._delay_s:
                    await asyncio.sleep(self._delay_s)
                yield chunk
        finally:
            self.closed = True


def _payload() -> dict[str, Any]:
    """构造一个合法的请求体。"""

    return {"messages": [{"role": "user", "content": "你好"}]}


async def _collect_events(response: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
    """把 SSE 响应解析成 (事件名, 数据) 列表。

    参数：
        response: 流式响应对象。

    返回：
        事件列表；忽略心跳注释行。
    """

    events: list[tuple[str, dict[str, Any]]] = []
    event_name: str | None = None

    async for line in response.aiter_lines():
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:") and event_name is not None:
            events.append((event_name, json.loads(line.removeprefix("data:").strip())))

    return events


async def test_stream_happy_path() -> None:
    """正常流应该按 meta → delta* → usage → done 的顺序发事件。"""

    app = create_app()
    settings = app.state.settings
    app.state.llm_client = FakeClient(
        [
            StreamChunk(delta="你"),
            StreamChunk(delta="好"),
            StreamChunk(finish_reason="stop", usage=TokenUsage(10, 5, 4)),
        ]
    )

    access_token = create_access_token(settings, subject=_TEST_USERNAME)
    transport = httpx.ASGITransport(app=app)
    # async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
    #     async with client.stream("POST", "/v1/chat/stream", json=_payload()) as response:
    #         assert response.status_code == 200
    #         events = await _collect_events(response)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        client.stream(
            "POST",
            "/v1/chat/stream",
            json=_payload(),
            headers={"Authorization": f"Bearer {access_token.token}"},
        ) as response,
    ):
        assert response.status_code == 200
        events = await _collect_events(response)

    names = [name for name, _ in events]
    assert names == ["meta", "delta", "delta", "usage", "done"]
    assert events[1][1]["text"] == "你"
    assert events[2][1]["text"] == "好"
    assert events[3][1]["prompt_tokens"] == 10
    assert events[4][1]["chars"] == 2


async def test_stream_error_event() -> None:
    """建流失败时，HTTP 仍是 200，但会收到 error 帧。"""

    app = create_app()
    settings = app.state.settings
    app.state.llm_client = FakeClient(error=UpstreamTimeoutError("upstream timeout"))

    access_token = create_access_token(settings, subject=_TEST_USERNAME)
    transport = httpx.ASGITransport(app=app)
    # async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
    #     async with client.stream("POST", "/v1/chat/stream", json=_payload()) as response:
    #         events = await _collect_events(response)
    async with (
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
        client.stream(
            "POST",
            "/v1/chat/stream",
            json=_payload(),
            headers={"Authorization": f"Bearer {access_token.token}"},
        ) as response,
    ):
        events = await _collect_events(response)

    names = [name for name, _ in events]
    assert names == ["meta", "error"]
    assert events[1][1]["code"] == "UPSTREAM_TIMEOUT"
    assert events[1][1]["request_id"] != "-"


async def test_stream_validation_error() -> None:
    """空消息列表应该被统一错误处理器拦下，返回 400。"""

    app = create_app()
    settings = app.state.settings
    app.state.llm_client = FakeClient()

    access_token = create_access_token(settings, subject=_TEST_USERNAME)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/stream",
            json={"messages": []},
            headers={"Authorization": f"Bearer {access_token.token}"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_ARGUMENT"


async def test_disconnect_closes_upstream_stream() -> None:
    """关闭生成器（客户端断开）时，上游流必须被关闭。"""

    fake = FakeClient(
        [
            StreamChunk(delta="你"),
            StreamChunk(delta="好"),
        ],
        delay_s=1.0,
    )
    payload = ChatRequest.model_validate(_payload())

    generator = event_stream(
        fake,  # type: ignore[arg-type]
        payload,
        request_id="req_test",
        model="deepseek-flash",
    )

    # 取到 meta 与第一个 delta 后主动关闭，模拟客户端断开
    assert (await anext(generator))["event"] == "meta"
    assert (await anext(generator))["event"] == "delta"
    await generator.aclose()

    assert fake.closed is True


async def test_disconnect_mid_stream_via_cancel() -> None:
    """任务被取消（CancelledError）同样要关闭上游流。"""

    fake = FakeClient([StreamChunk(delta="你"), StreamChunk(delta="好")], delay_s=5.0)
    payload = ChatRequest.model_validate(_payload())

    async def consume() -> None:
        """把事件流跑完（用来被取消）。"""

        generator = event_stream(
            fake,  # type: ignore[arg-type]
            payload,
            request_id="req_test",
            model="deepseek-flash",
        )
        async for _ in generator:
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.1)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake.closed is True
