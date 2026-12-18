# 文件：tests/test_memory.py
"""会话记忆的测试。

覆盖五类：
1. 存储、裁剪、TTL；
2. 用户级会话隔离（读、写、索引、幂等）；
3. 幂等占位与会话列表：按活跃时间倒序、过滤僵尸条目；
4. 上下文：system 与新问题必留、超预算丢最旧；
5. 端到端：第二轮请求能看到第一轮问答，重复提交返回 409，
   两个 JWT 用户使用同一 session_id 互不可见。
"""

from __future__ import annotations

from typing import Any

import fakeredis.aioredis
import httpx

from app.core.security import create_access_token
from app.llm.stream import StreamChunk
from app.llm.usage import TokenUsage
from app.main import create_app
from app.memory.context import build_context, estimate_tokens
from app.memory.store import SessionStore
from app.schemas.chat import ChatMessage, ChatRole

_TEST_USERNAME = "demo"
_TEST_PASSWORD = "test-password"


def _redis() -> fakeredis.aioredis.FakeRedis:
    """构造一个进程内 Redis。"""

    return fakeredis.aioredis.FakeRedis(decode_responses=True)


def _store(redis: Any, *, user_id: str = "demo", max_messages: int = 40) -> SessionStore:
    """构造存储。"""

    return SessionStore(redis, user_id=user_id, ttl_s=60, max_messages=max_messages)


async def test_append_and_load_roundtrip() -> None:
    """写入两条，读出来顺序与内容都要对。"""

    store = _store(_redis())
    await store.append_messages(
        "sess-0001",
        [
            ChatMessage(role=ChatRole.USER, content="你好"),
            ChatMessage(role=ChatRole.ASSISTANT, content="你好，有什么可以帮你"),
        ],
    )

    messages = await store.load_messages("sess-0001")

    assert [message.content for message in messages] == ["你好", "你好，有什么可以帮你"]
    assert messages[0].role is ChatRole.USER


async def test_trim_keeps_latest_messages() -> None:
    """超过条数上限时，只保留最近的 N 条。"""

    store = _store(_redis(), max_messages=3)
    for index in range(5):
        await store.append_messages(
            "sess-0002",
            [ChatMessage(role=ChatRole.USER, content=f"第{index}条")],
        )

    messages = await store.load_messages("sess-0002")

    assert [message.content for message in messages] == ["第2条", "第3条", "第4条"]


async def test_ttl_is_set() -> None:
    """写入后消息键必须带 TTL，避免永久占用内存。"""

    redis = _redis()
    store = _store(redis)
    await store.append_messages("sess-0003", [ChatMessage(role=ChatRole.USER, content="hi")])

    ttl = await redis.ttl("chat:user:demo:session:sess-0003:messages")

    assert 0 < ttl <= 60


async def test_acquire_request_is_exclusive() -> None:
    """同一个 request_id 只能成功占位一次。"""

    store = _store(_redis())

    assert await store.acquire_request("req_1234567890") is True
    assert await store.acquire_request("req_1234567890") is False


async def test_list_sessions_filters_expired() -> None:
    """列表按活跃时间倒序，且过滤掉已过期的僵尸条目。"""

    redis = _redis()
    store = _store(redis)
    await store.append_messages("sess-aaaa", [ChatMessage(role=ChatRole.USER, content="a")])
    await store.append_messages("sess-bbbb", [ChatMessage(role=ChatRole.USER, content="b")])
    await redis.delete("chat:user:demo:session:sess-aaaa:messages")

    sessions = await store.list_sessions()

    assert sessions == ["sess-bbbb"]


async def test_users_are_isolated_in_same_session_id() -> None:
    """两个用户使用同一 session_id 时，读写、索引、幂等键都互不可见。"""

    redis = _redis()
    alice = _store(redis, user_id="alice")
    bob = _store(redis, user_id="bob")
    await alice.append_messages(
        "sess-shared", [ChatMessage(role=ChatRole.USER, content="A 的秘密")]
    )

    assert await bob.load_messages("sess-shared") == []
    assert await bob.list_sessions() == []
    assert await alice.list_sessions() == ["sess-shared"]

    await bob.append_messages("sess-shared", [ChatMessage(role=ChatRole.USER, content="B 的问题")])
    assert [m.content for m in await alice.load_messages("sess-shared")] == ["A 的秘密"]

    assert await alice.acquire_request("req_shared_id") is True
    assert await bob.acquire_request("req_shared_id") is True


def test_estimate_tokens_prefers_overestimate() -> None:
    """中文按 1 token/字，估算不能低于字符数太多。"""

    assert estimate_tokens("你好世界") == 4
    assert estimate_tokens("") == 1
    assert estimate_tokens("hello") >= 1


def test_build_context_keeps_system_and_question() -> None:
    """预算再小，system 与新问题也必须保留。"""

    history = [ChatMessage(role=ChatRole.USER, content="很久以前的问题" * 10)]

    context = build_context(
        history,
        new_user_message="现在的问题",
        max_tokens=20,
        system_prompt="你是助手",
    )

    assert context[0]["role"] == "system"
    assert context[-1] == {"role": "user", "content": "现在的问题"}


def test_build_context_drops_oldest_first() -> None:
    """预算不足时从最旧的历史开始丢。"""

    history = [
        ChatMessage(role=ChatRole.USER, content="旧" * 50),
        ChatMessage(role=ChatRole.ASSISTANT, content="新" * 5),
    ]

    context = build_context(history, new_user_message="问", max_tokens=20)

    contents = [item["content"] for item in context]
    assert "旧" * 50 not in contents
    assert "新" * 5 in contents
    assert contents[-1] == "问"


class FakeClient:
    """假的模型客户端，记录收到的上下文。"""

    def __init__(self) -> None:
        """初始化调用记录。"""

        self.calls: list[list[dict[str, Any]]] = []

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: Any = None,
        temperature: float = 0.2,
    ) -> Any:
        """记录上下文并返回固定回答。"""

        self.calls.append(messages)
        yield StreamChunk(delta="答案")
        yield StreamChunk(finish_reason="stop", usage=TokenUsage(10, 2, 0))


async def _collect(response: httpx.Response) -> list[str]:
    """收集 SSE 事件名。"""

    names: list[str] = []
    current = None
    async for line in response.aiter_lines():
        if line.startswith("event:"):
            current = line.removeprefix("event:").strip()
        elif line.startswith("data:") and current is not None:
            names.append(current)
    return names


async def test_chat_session_persists_and_reuses_history() -> None:
    """第二轮请求必须能拿到第一轮的问答。"""

    app = create_app()
    settings = app.state.settings
    app.state.redis = _redis()
    fake = FakeClient()
    app.state.llm_client = fake

    access_token = create_access_token(settings, subject=_TEST_USERNAME)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "session_id": "sess-e2e-1",
                "messages": [{"role": "user", "content": "第一问"}],
            },
            headers={
                "Authorization": f"Bearer {access_token.token}",
                "X-Request-ID": "req_e2e_0001",
            },
        ) as response:
            await _collect(response)

        async with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "session_id": "sess-e2e-1",
                "messages": [{"role": "user", "content": "第二问"}],
            },
            headers={
                "Authorization": f"Bearer {access_token.token}",
                "X-Request-ID": "req_e2e_0002",
            },
        ) as response:
            await _collect(response)

    second_context = fake.calls[1]
    contents = [item["content"] for item in second_context]

    assert "第一问" in contents
    assert "答案" in contents
    assert contents[-1] == "第二问"


async def test_duplicate_request_id_returns_409() -> None:
    """同一个 request_id 第二次提交必须返回 409。"""

    app = create_app()
    app.state.redis = _redis()
    app.state.llm_client = FakeClient()
    settings = app.state.settings

    access_token = create_access_token(settings, subject=_TEST_USERNAME)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post(
            "/v1/chat/stream",
            json={"session_id": "sess-dup-1", "messages": [{"role": "user", "content": "hi"}]},
            headers={
                "Authorization": f"Bearer {access_token.token}",
                "X-Request-ID": "req_dup_0001",
            },
        )
        assert first.status_code == 200

        second = await client.post(
            "/v1/chat/stream",
            json={"session_id": "sess-dup-1", "messages": [{"role": "user", "content": "hi"}]},
            headers={
                "Authorization": f"Bearer {access_token.token}",
                "X-Request-ID": "req_dup_0001",
            },
        )

    assert second.status_code == 409
    assert second.json()["error"]["code"] == "CONFLICT"
