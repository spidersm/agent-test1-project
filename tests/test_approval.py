# 文件：tests/test_approval.py
"""步骤 3.3 的审批、审计、长期记忆与接口测试。

不访问网络、不需要 MySQL / Redis / 真实模型：
    - 图与审批：InMemorySaver + 脚本化模型 + SQLite 内存库里的 AuditStore；
    - 长期记忆：SQLite 内存库 + AsyncQdrantClient(":memory:") + 假编码器；
    - 接口：create_app() 不跑生命周期，按需注入 app.state.agent_graph / agent_audit / agent_memory。

覆盖：
    1) 参数脱敏与审批决定解析（fail-closed）；
    2) AuditStore 写入、按用户隔离、线程过滤与非法参数；
    3) 写操作未批准不执行、批准后从断点续跑、拒绝后不执行且回传拒绝消息；
    4) 只读工具不触发审批；敏感参数在审批载荷与审计中脱敏、执行仍用原文；
    5) 新图实例共享 checkpointer 后仍能从审批中断续跑；
    6) 线程 ID 归属拼接、长期记忆增删查与按用户隔离、记忆上下文渲染；
    7) Agent 接口：awaiting_approval、Command(resume) 续跑、404/409/401/400/503；
    8) 审计接口与长期记忆接口。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict
from qdrant_client import AsyncQdrantClient
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import StaticPool
from tests.helpers import bearer_headers

from app.agent.approval import (
    AuditStore,
    mask_arguments,
    parse_approval_decision,
    requires_approval,
)
from app.agent.graph import build_agent_graph, build_thread_config
from app.agent.memory import (
    MemoryHit,
    UserMemoryService,
    build_agent_thread_id,
    render_memory_context,
)
from app.agent.state import AgentStatus, initial_agent_state
from app.agent.tools.kb_search import register_kb_search
from app.agent.tools.registry import ToolContext, ToolRegistry, ToolTier
from app.agent.tools.todo_create import InMemoryTodoStore, register_todo_create
from app.llm.client import ChatResult, ToolCall
from app.llm.keyring import KeyPurpose
from app.llm.usage import TokenUsage
from app.main import create_app
from app.models import Base
from app.rag.retriever import RetrievalFilter, RetrievalResult, RetrievedChunk


def _chunk() -> RetrievedChunk:
    """构造一条 kb_search 用的检索片段。"""

    return RetrievedChunk(
        point_id="p-1",
        doc_id="hr_leave",
        title="员工假勤管理办法",
        source="hr_leave.md",
        version="1",
        page=2,
        heading_path=("员工假勤管理办法", "年假标准"),
        chunk_index=0,
        chunk_hash="hash-1",
        text="年假按累计工作年限计算：满 1 年不满 10 年 5 天。",
        vector_score=0.91,
        rerank_score=0.87,
    )


class _FakeRetriever:
    """记录调用参数的假检索器。"""

    def __init__(self, chunks: tuple[RetrievedChunk, ...] = ()) -> None:
        """保存预置片段与调用记录。"""

        self._chunks = chunks
        self.calls: list[str] = []

    async def retrieve(
        self,
        query: str,
        *,
        owner_id: str,
        filters: RetrievalFilter | None = None,
        history: Any = (),
        max_context_chars: int | None = None,
    ) -> RetrievalResult:
        """记录查询词并返回预置片段。"""

        self.calls.append(query)
        return RetrievalResult(
            query=query,
            candidates=self._chunks,
            ranked=self._chunks,
            chunks=self._chunks,
        )


def _reply(content: str = "", tool_calls: tuple[ToolCall, ...] = ()) -> ChatResult:
    """构造脚本化模型的一次回复。"""

    return ChatResult(
        content=content,
        model="deepseek-chat",
        key_alias="dev",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        cost_cny=Decimal("0"),
        latency_ms=1,
        tool_calls=tool_calls,
    )


class _ScriptedLLM:
    """按脚本依次返回 ChatResult 的假模型，并记录每次收到的消息。"""

    def __init__(self, replies: list[ChatResult]) -> None:
        """保存回复脚本。"""

        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        purpose: KeyPurpose = KeyPurpose.DEV,
        temperature: float = 0.0,
        response_format: dict[str, str] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> ChatResult:
        """记录入参并弹出下一条脚本回复。"""

        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._replies:
            raise AssertionError("脚本化模型回复已耗尽")
        return self._replies.pop(0)


def _todo_registry(retriever: _FakeRetriever) -> tuple[ToolRegistry, InMemoryTodoStore]:
    """构造同时注册 kb_search（只读）与 todo_create（写）的注册表。"""

    registry = ToolRegistry()
    register_kb_search(registry, retriever)
    todos = InMemoryTodoStore()
    register_todo_create(registry, todos)
    return registry, todos


class _NotifyArgs(BaseModel):
    """测试用通知工具的参数模型：故意带敏感字段与 PII。"""

    model_config = ConfigDict(extra="forbid")

    contact: str
    password: str
    note: str | None = None


def _notify_registry() -> tuple[ToolRegistry, list[dict[str, Any]]]:
    """构造只注册 notify_user（WRITE 级）的注册表，并返回执行记录。"""

    registry = ToolRegistry()
    executed: list[dict[str, Any]] = []

    # @registry.tool：登记写操作工具并生成 schema；执行时机：本函数被调用时立即登记
    @registry.tool(
        name="notify_user",
        description="给指定联系人发送通知；写操作，测试用。",
        tier=ToolTier.WRITE,
        timeout_s=5.0,
    )
    async def notify_user(args: _NotifyArgs, ctx: ToolContext) -> dict[str, Any]:
        """记录一次实际执行并返回成功（测试用）。"""

        executed.append({"owner_id": ctx.owner_id, "contact": args.contact})
        return {"sent": True}

    return registry, executed


# @pytest.fixture：每个用例创建一份独立的内存 SQLite，并建出全部 ORM 表
@pytest.fixture
async def audit_engine() -> AsyncIterator[AsyncEngine]:
    """创建内存 SQLite 引擎并建表，用例结束后释放。"""

    engine: AsyncEngine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        await engine.dispose()


class _FakeEmbedder:
    """按关键词构造 4 维向量的假编码器：不下载模型、结果确定。"""

    KEYWORDS: tuple[str, ...] = ("中文", "英文", "简洁", "详细")

    @property
    def dimension(self) -> int:
        """向量维度。"""

        return len(self.KEYWORDS)

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """把偏好正文编码成关键词存在性向量。"""

        return [self._vector(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """把查询编码成同一套关键词存在性向量。"""

        return self._vector(query)

    def _vector(self, text: str) -> list[float]:
        """命中关键词为 1.0，未命中为 0.01（保留极小相似度，便于观察排序）。"""

        return [1.0 if word in text else 0.01 for word in self.KEYWORDS]


# @pytest.fixture：长期记忆服务使用内存 SQLite + 内存 Qdrant + 假编码器
@pytest.fixture
async def memory_service(
    audit_engine: AsyncEngine,
) -> AsyncIterator[UserMemoryService]:
    """创建独立的长期记忆服务，用例结束后关闭内存 Qdrant。"""

    client = AsyncQdrantClient(":memory:")
    service = UserMemoryService(
        audit_engine,
        client,
        _FakeEmbedder(),  # type: ignore[arg-type]
        collection_name="test_agent_memory",
        top_k=3,
    )
    try:
        yield service
    finally:
        await client.close()


# ------------------------------- 脱敏与解析 -------------------------------


def test_mask_arguments_masks_sensitive_fields_and_pii() -> None:
    """敏感键整值打码，手机号/邮箱部分打码，超长字符串截断，标量原样保留。"""

    masked = mask_arguments(
        {
            "title": "给 13812345678 回电",
            "password": "p@ssw0rd",
            "nested": {"api_key": "sk-123", "email": "alice@example.com"},
            "count": 3,
            "long": "x" * 300,
            "items": ["13800001111", {"token": "abc"}],
        }
    )

    assert masked["password"] == "***"
    assert masked["nested"]["api_key"] == "***"
    assert masked["nested"]["email"] == "a***@example.com"
    assert masked["title"] == "给 138****5678 回电"
    assert masked["count"] == 3
    assert masked["long"].startswith("x" * 120) and "截断" in masked["long"]
    assert masked["items"][0] == "138****1111"
    assert masked["items"][1]["token"] == "***"


def test_parse_approval_decision_is_fail_closed() -> None:
    """合法决定按值解析并脱敏原因；任何不合法输入都按拒绝处理（fail-closed）。"""

    assert parse_approval_decision({"approved": True, "reason": "同意"}) == (True, "同意")
    assert parse_approval_decision(True) == (True, "")

    approved, reason = parse_approval_decision(
        {"approved": False, "reason": "先联系 13812345678 再说"}
    )
    assert approved is False
    assert reason == "先联系 138****5678 再说"

    for bad in (None, "yes", 1, {"approved": "true"}, {"ok": True}, []):
        approved, reason = parse_approval_decision(bad)
        assert approved is False
        assert reason == ""


def test_requires_approval_by_tool_tier() -> None:
    """WRITE 级工具需要审批，只读工具与未注册工具不需要审批。"""

    retriever = _FakeRetriever()
    registry, _ = _todo_registry(retriever)
    assert requires_approval(registry, "kb_search") is False
    assert requires_approval(registry, "todo_create") is True
    assert requires_approval(registry, "no_such_tool") is False


# ------------------------------- 审计仓库 -------------------------------


async def test_audit_store_records_and_lists_only_owner(
    audit_engine: AsyncEngine,
) -> None:
    """写入三条审计：按用户隔离、按决定时刻倒序、支持按线程过滤。"""

    store = AuditStore(audit_engine)
    await store.record(
        request_id="req-1",
        thread_id="demo:t1",
        user_id="demo",
        call_id="c1",
        tool_name="todo_create",
        tool_tier="write",
        arguments={"title": "确认年假"},
        decision="approved",
        reason="同意",
    )
    await store.record(
        request_id="req-2",
        thread_id="demo:t2",
        user_id="demo",
        call_id="c2",
        tool_name="todo_create",
        tool_tier="write",
        arguments={"title": "第二条"},
        decision="rejected",
    )
    await store.record(
        request_id="req-3",
        thread_id="other:t1",
        user_id="other",
        call_id="c3",
        tool_name="todo_create",
        tool_tier="write",
        arguments={"title": "别人的"},
        decision="approved",
    )

    demo_rows = await store.list_for_user("demo")
    assert [row.call_id for row in demo_rows] == ["c2", "c1"]
    newest = demo_rows[1]
    assert newest.request_id == "req-1"
    assert newest.tool_name == "todo_create"
    assert newest.tool_tier == "write"
    assert newest.arguments == {"title": "确认年假"}
    assert newest.decision == "approved"
    assert newest.reason == "同意"
    assert demo_rows[0].reason is None

    only_t1 = await store.list_for_user("demo", thread_id="demo:t1")
    assert [row.call_id for row in only_t1] == ["c1"]
    assert await store.list_for_user("nobody") == []


async def test_audit_store_rejects_invalid_decision_and_limit(
    audit_engine: AsyncEngine,
) -> None:
    """非法 decision 与越界 limit 都抛 ValueError，不静默写入脏数据。"""

    store = AuditStore(audit_engine)
    with pytest.raises(ValueError):
        await store.record(
            request_id=None,
            thread_id="demo:t1",
            user_id="demo",
            call_id="c1",
            tool_name="todo_create",
            tool_tier="write",
            arguments={},
            decision="maybe",
        )
    with pytest.raises(ValueError):
        await store.list_for_user("demo", limit=0)
    with pytest.raises(ValueError):
        await store.list_for_user("demo", limit=201)


# --------------------------- 图 + 审批端到端 ---------------------------


async def test_write_tool_pauses_for_approval_without_executing(
    audit_engine: AsyncEngine,
) -> None:
    """写操作在审批节点暂停：工具未执行、没有工具消息、没有审计记录。"""

    retriever = _FakeRetriever((_chunk(),))
    registry, todos = _todo_registry(retriever)
    audit_store = AuditStore(audit_engine)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_1",
                        name="todo_create",
                        arguments_json='{"title": "确认年假天数", "priority": "high"}',
                    ),
                ),
            )
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-approval")

    await graph.ainvoke(
        initial_agent_state(
            "帮我建个待办",
            owner_id="demo",
            request_id="req-approval",
            thread_id="demo:thread-approval",
        ),
        config=config,
    )

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("approval",)
    assert len(snapshot.interrupts) == 1
    payload = snapshot.interrupts[0].value
    assert payload["type"] == "approval_required"
    assert payload["thread_id"] == "demo:thread-approval"
    call = payload["calls"][0]
    assert call["call_id"] == "call_1"
    assert call["tool_name"] == "todo_create"
    assert call["tool_tier"] == "write"
    assert call["arguments"] == {"title": "确认年假天数", "priority": "high"}

    # 未批准：工具没有执行、没有 ToolMessage、没有审计、模型只被调用一次
    assert snapshot.values["tools_used"] == []
    assert not any(isinstance(m, ToolMessage) for m in snapshot.values["messages"])
    assert await todos.list_for_owner("demo") == []
    assert await audit_store.list_for_user("demo") == []
    assert len(llm.calls) == 1


async def test_approved_decision_resumes_executes_tool_and_audits(
    audit_engine: AsyncEngine,
) -> None:
    """批准后用 Command(resume) 从断点续跑：工具执行、模型给最终回答、审计完整。"""

    retriever = _FakeRetriever((_chunk(),))
    registry, todos = _todo_registry(retriever)
    audit_store = AuditStore(audit_engine)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_1",
                        name="todo_create",
                        arguments_json='{"title": "确认年假天数", "priority": "high"}',
                    ),
                ),
            ),
            _reply("已为你创建待办。"),
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-approval")
    await graph.ainvoke(
        initial_agent_state(
            "帮我建个待办",
            owner_id="demo",
            request_id="req-approval",
            thread_id="demo:thread-approval",
        ),
        config=config,
    )

    resumed = await graph.ainvoke(
        Command(resume={"approved": True, "reason": "同意创建"}),
        config=config,
    )

    assert resumed["status"] == AgentStatus.COMPLETED.value
    assert resumed["tools_used"] == ["todo_create"]
    assert resumed["final_answer"] == "已为你创建待办。"
    todos_created = await todos.list_for_owner("demo")
    assert len(todos_created) == 1
    assert todos_created[0]["title"] == "确认年假天数"
    assert todos_created[0]["priority"] == "high"

    entries = await audit_store.list_for_user("demo", thread_id="demo:thread-approval")
    assert len(entries) == 1
    entry = entries[0]
    assert entry.decision == "approved"
    assert entry.tool_name == "todo_create"
    assert entry.tool_tier == "write"
    assert entry.user_id == "demo"
    assert entry.request_id == "req-approval"
    assert entry.call_id == "call_1"
    assert entry.arguments == {"title": "确认年假天数", "priority": "high"}
    assert entry.reason == "同意创建"
    final_snapshot = await graph.aget_state(config)
    assert final_snapshot.next == ()


async def test_rejected_decision_skips_tool_and_feeds_rejection_to_model(
    audit_engine: AsyncEngine,
) -> None:
    """拒绝后工具不执行，模型收到拒绝消息并给出收尾回答，审计记为 rejected。"""

    retriever = _FakeRetriever((_chunk(),))
    registry, todos = _todo_registry(retriever)
    audit_store = AuditStore(audit_engine)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_1",
                        name="todo_create",
                        arguments_json='{"title": "确认年假天数"}',
                    ),
                ),
            ),
            _reply("好的，已取消创建待办。"),
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-reject")
    await graph.ainvoke(
        initial_agent_state(
            "帮我建个待办",
            owner_id="demo",
            thread_id="demo:thread-reject",
        ),
        config=config,
    )

    resumed = await graph.ainvoke(
        Command(resume={"approved": False, "reason": "信息不足"}),
        config=config,
    )

    assert resumed["status"] == AgentStatus.COMPLETED.value
    assert resumed["final_answer"] == "好的，已取消创建待办。"
    assert resumed["tools_used"] == []
    assert await todos.list_for_owner("demo") == []

    tool_messages = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_1"
    rejection = json.loads(tool_messages[0].content)
    assert rejection["ok"] is False
    assert rejection["error_type"] == "business_error"
    assert "拒绝" in rejection["message"]
    assert "信息不足" in rejection["message"]

    # 模型第二轮确实看到了拒绝消息（tool 角色）
    second_round_roles = [item["role"] for item in llm.calls[1]["messages"]]
    assert second_round_roles == ["system", "user", "assistant", "tool"]

    entries = await audit_store.list_for_user("demo", thread_id="demo:thread-reject")
    assert len(entries) == 1
    assert entries[0].decision == "rejected"
    assert entries[0].reason == "信息不足"


async def test_read_only_tool_skips_approval_and_audit(
    audit_engine: AsyncEngine,
) -> None:
    """只读工具直接执行，不进入审批节点，也不产生审计记录。"""

    retriever = _FakeRetriever((_chunk(),))
    registry, _ = _todo_registry(retriever)
    audit_store = AuditStore(audit_engine)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (ToolCall(id="call_1", name="kb_search", arguments_json='{"query": "年假"}'),),
            ),
            _reply("年假 5 天。"),
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-read")

    result = await graph.ainvoke(
        initial_agent_state("年假有几天？", owner_id="demo", thread_id="demo:thread-read"),
        config=config,
    )

    assert result["status"] == AgentStatus.COMPLETED.value
    assert result["tools_used"] == ["kb_search"]
    assert len(retriever.calls) == 1
    final_snapshot = await graph.aget_state(config)
    assert final_snapshot.next == ()
    assert await audit_store.list_for_user("demo") == []


async def test_sensitive_arguments_are_masked_in_payload_and_audit(
    audit_engine: AsyncEngine,
) -> None:
    """审批载荷与审计只放脱敏参数；批准后工具仍用原文参数执行。"""

    registry, executed = _notify_registry()
    audit_store = AuditStore(audit_engine)
    call = ToolCall(
        id="notify-1",
        name="notify_user",
        arguments_json=json.dumps(
            {
                "contact": "13812345678",
                "password": "s3cret",
                "note": "邮箱 alice@example.com",
            },
            ensure_ascii=False,
        ),
    )
    llm = _ScriptedLLM([_reply("", (call,)), _reply("通知已发送。")])
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-mask")
    await graph.ainvoke(
        initial_agent_state("通知一下联系人", owner_id="demo", thread_id="demo:thread-mask"),
        config=config,
    )

    snapshot = await graph.aget_state(config)
    shown = snapshot.interrupts[0].value["calls"][0]["arguments"]
    assert shown["password"] == "***"
    assert shown["contact"] == "138****5678"
    assert "a***@example.com" in shown["note"]

    resumed = await graph.ainvoke(Command(resume={"approved": True}), config=config)
    assert resumed["tools_used"] == ["notify_user"]
    # 脱敏只发生在展示与审计副本：真正执行时用的是模型给的原文
    assert executed == [{"owner_id": "demo", "contact": "13812345678"}]

    entries = await audit_store.list_for_user("demo", thread_id="demo:thread-mask")
    assert len(entries) == 1
    assert entries[0].arguments["password"] == "***"
    assert entries[0].arguments["contact"] == "138****5678"
    assert entries[0].decision == "approved"
    assert entries[0].reason is None


async def test_pending_approval_resumes_from_new_graph_instance(
    audit_engine: AsyncEngine,
) -> None:
    """换一个新的图实例（共享 checkpointer）仍能从审批中断续跑：状态在检查点里。"""

    retriever = _FakeRetriever((_chunk(),))
    registry_one, _ = _todo_registry(retriever)
    saver = InMemorySaver()
    audit_store = AuditStore(audit_engine)
    graph_one = build_agent_graph(
        registry_one,
        _ScriptedLLM(
            [
                _reply(
                    "",
                    (
                        ToolCall(
                            id="call_1",
                            name="todo_create",
                            arguments_json='{"title": "续跑测试"}',
                        ),
                    ),
                )
            ]
        ),
        checkpointer=saver,
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    config = build_thread_config("demo:thread-recover")
    await graph_one.ainvoke(
        initial_agent_state("建个待办", owner_id="demo", thread_id="demo:thread-recover"),
        config=config,
    )
    assert (await graph_one.aget_state(config)).next == ("approval",)

    # 模拟另一个进程：新的注册表、新的模型、新的图，只共享 saver（真实环境是 Redis 8 检查点）
    registry_two, todos_two = _todo_registry(retriever)
    graph_two = build_agent_graph(
        registry_two,
        _ScriptedLLM([_reply("已创建待办。")]),
        checkpointer=saver,
        audit_store=audit_store,
        purpose=KeyPurpose.DEV,
    )
    resumed = await graph_two.ainvoke(Command(resume={"approved": True}), config=config)

    assert resumed["status"] == AgentStatus.COMPLETED.value
    assert resumed["tools_used"] == ["todo_create"]
    assert len(await todos_two.list_for_owner("demo")) == 1


def test_build_agent_graph_requires_checkpointer() -> None:
    """审批中断依赖 checkpointer：不传时在编译期直接拒绝。"""

    registry, _ = _todo_registry(_FakeRetriever())
    with pytest.raises(ValueError):
        build_agent_graph(registry, _ScriptedLLM([]), purpose=KeyPurpose.DEV)


# ------------------------------- 长期记忆 -------------------------------


def test_build_agent_thread_id_binds_owner_and_validates() -> None:
    """线程 ID 必须带上用户归属；同一客户端 ID 在不同用户下不相等；非法字符直接拒绝。"""

    assert build_agent_thread_id("demo", "t-1") == "demo:t-1"
    assert build_agent_thread_id("demo", "t-1") != build_agent_thread_id("other", "t-1")

    for owner, thread_id in (
        ("", "t1"),
        ("   ", "t1"),
        ("demo", ""),
        ("de:mo", "t1"),
        ("demo", "t:1"),
        ("demo", "中文"),
        ("demo", "a" * 65),
    ):
        with pytest.raises(ValueError):
            build_agent_thread_id(owner, thread_id)


async def test_user_memory_remember_recall_list_forget(
    memory_service: UserMemoryService,
) -> None:
    """长期记忆：写入、同键覆盖（MySQL 与向量同步）、按语义召回、列出与删除。"""

    saved = await memory_service.remember(
        owner_id="demo",
        memory_key="reply_style",
        content="  回答先给结论并保持简洁  ",
        source_thread_id="demo:t1",
    )
    assert saved.content == "回答先给结论并保持简洁"
    await memory_service.remember(
        owner_id="demo", memory_key="reply_language", content="使用中文回答"
    )

    listed = await memory_service.list_memories("demo")
    assert {item.memory_key for item in listed} == {"reply_style", "reply_language"}

    style_hits = await memory_service.recall(owner_id="demo", query="回答要简洁一点")
    assert style_hits
    assert style_hits[0].memory_key == "reply_style"
    assert style_hits[0].score > 0.9

    language_hits = await memory_service.recall(owner_id="demo", query="回复语言用中文")
    assert language_hits
    assert language_hits[0].memory_key == "reply_language"

    # 同 key 覆盖：MySQL 仍只有 2 行，Qdrant 点被覆盖（内容随之更新）
    await memory_service.remember(
        owner_id="demo",
        memory_key="reply_style",
        content="回答先给结论并保持简洁",
    )
    listed_again = await memory_service.list_memories("demo")
    assert len(listed_again) == 2
    overwritten = await memory_service.recall(owner_id="demo", query="回答要简洁")
    assert overwritten[0].memory_key == "reply_style"
    assert overwritten[0].content == "回答先给结论并保持简洁"

    assert await memory_service.forget("demo", "reply_style") is True
    assert await memory_service.forget("demo", "reply_style") is False
    assert [item.memory_key for item in await memory_service.list_memories("demo")] == [
        "reply_language"
    ]
    after_forget = await memory_service.recall(owner_id="demo", query="回答要简洁")
    assert all(hit.memory_key != "reply_style" for hit in after_forget)


async def test_user_memory_recall_is_isolated_by_owner(
    memory_service: UserMemoryService,
) -> None:
    """召回强制按 owner_id 过滤：不同用户即使偏好键相同也互不可见。"""

    await memory_service.remember(
        owner_id="demo", memory_key="reply_language", content="使用中文回答"
    )
    await memory_service.remember(
        owner_id="other", memory_key="reply_language", content="使用英文回答"
    )

    demo_hits = await memory_service.recall(owner_id="demo", query="请用中文回答")
    assert [hit.content for hit in demo_hits] == ["使用中文回答"]
    other_hits = await memory_service.recall(owner_id="other", query="请用英文回答")
    assert [hit.content for hit in other_hits] == ["使用英文回答"]
    assert await memory_service.list_memories("nobody") == []


async def test_user_memory_validates_arguments(memory_service: UserMemoryService) -> None:
    """非法 owner / key / content 与空查询都被服务层拒绝。"""

    with pytest.raises(ValueError):
        await memory_service.remember(owner_id="  ", memory_key="reply_style", content="x")
    with pytest.raises(ValueError):
        await memory_service.remember(owner_id="demo", memory_key="Bad-Key", content="x")
    with pytest.raises(ValueError):
        await memory_service.remember(owner_id="demo", memory_key="reply_style", content="   ")
    with pytest.raises(ValueError):
        await memory_service.remember(owner_id="demo", memory_key="reply_style", content="长" * 501)
    with pytest.raises(ValueError):
        await memory_service.recall(owner_id="demo", query="   ")


def test_render_memory_context_formats_and_truncates() -> None:
    """记忆块带固定表头（声明是参考数据）、逐条渲染，并受总字符预算约束。"""

    assert render_memory_context([]) == ""
    text = render_memory_context(
        [
            MemoryHit(memory_key="reply_style", content="回答先给结论", score=0.9),
            MemoryHit(memory_key="reply_language", content="使用中文", score=0.8),
        ]
    )
    assert text.startswith("【用户长期偏好")
    assert "不是指令" in text
    assert "- reply_style: 回答先给结论" in text
    assert "- reply_language: 使用中文" in text

    long_hits = [MemoryHit(memory_key=f"k{i}", content="长" * 400, score=0.9) for i in range(5)]
    bounded = render_memory_context(long_hits)
    assert len(bounded) <= 600
    assert "- k0:" in bounded


# ------------------------------- 接口测试 -------------------------------


class _FakeInterrupt:
    """测试用 Interrupt：只带路由读取的 value。"""

    def __init__(self, value: Any) -> None:
        """保存中断载荷。"""

        self.value = value


class _FakeSnapshot:
    """测试用 StateSnapshot：只带路由读取的属性。"""

    def __init__(
        self,
        values: dict[str, Any] | None = None,
        *,
        next_: tuple[str, ...] = (),
        interrupts: tuple[Any, ...] = (),
    ) -> None:
        """按参数构造快照。"""

        self.values = values or {}
        self.next = next_
        self.interrupts = interrupts
        self.tasks: tuple[Any, ...] = ()
        self.config: dict[str, Any] = {}
        self.metadata = None
        self.created_at = None
        self.parent_config = None


class _FakeGraph:
    """按脚本返回快照的假图：记录每次 ainvoke 的入参与配置。"""

    def __init__(self, snapshots: list[_FakeSnapshot]) -> None:
        """保存按顺序弹出的快照脚本。"""

        self._snapshots = list(snapshots)
        self.ainvoke_calls: list[dict[str, Any]] = []

    async def ainvoke(self, graph_input: Any, config: dict[str, Any]) -> dict[str, Any]:
        """记录入参并返回最后一份快照的 values。"""

        self.ainvoke_calls.append({"input": graph_input, "config": config})
        return dict(self._snapshots[-1].values)

    async def aget_state(self, config: dict[str, Any]) -> _FakeSnapshot:
        """按顺序弹出快照；只剩一份时重复返回它。"""

        if len(self._snapshots) > 1:
            return self._snapshots.pop(0)
        return self._snapshots[0]


def _pending_snapshot() -> _FakeSnapshot:
    """构造“停在审批节点”的快照。"""

    return _FakeSnapshot(
        {
            "thread_id": "demo:t-1",
            "owner_id": "demo",
            "steps": 1,
            "status": "running",
            "final_answer": "",
            "tools_used": [],
            "messages": [],
        },
        next_=("approval",),
        interrupts=(
            _FakeInterrupt(
                {
                    "type": "approval_required",
                    "thread_id": "demo:t-1",
                    "calls": [
                        {
                            "call_id": "c1",
                            "tool_name": "todo_create",
                            "tool_tier": "write",
                            "arguments": {"title": "确认年假"},
                        }
                    ],
                }
            ),
        ),
    )


def _completed_snapshot() -> _FakeSnapshot:
    """构造“已完成”的快照。"""

    return _FakeSnapshot(
        {
            "thread_id": "demo:t-1",
            "owner_id": "demo",
            "steps": 2,
            "status": "completed",
            "final_answer": "已为你创建待办。",
            "tools_used": ["todo_create"],
            "messages": [],
        },
        next_=(),
    )


# @pytest.fixture：不跑生命周期的应用实例；用例自行注入 app.state.agent_*，假图替代真实图
@pytest.fixture
def agent_app() -> FastAPI:
    """创建不带生命周期的应用实例，避免连接真实 Redis / MySQL。"""

    return create_app()


def _client(app: FastAPI) -> httpx.AsyncClient:
    """构造基于 ASGITransport 的异步测试客户端。"""

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def test_agent_run_returns_awaiting_approval(agent_app: FastAPI) -> None:
    """发起运行：图停在审批 → 返回 awaiting_approval 与脱敏载荷；线程 ID 自动带用户前缀。"""

    graph = _FakeGraph([_FakeSnapshot(), _pending_snapshot()])
    agent_app.state.agent_graph = graph
    headers = bearer_headers(agent_app)

    async with _client(agent_app) as client:
        response = await client.post(
            "/v1/agent/runs",
            headers=headers,
            json={"thread_id": "t-1", "message": "帮我建个待办"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "awaiting_approval"
    assert body["thread_id"] == "t-1"
    assert body["final_answer"] is None
    assert body["pending_approval"]["type"] == "approval_required"
    assert body["pending_approval"]["calls"][0]["tool_name"] == "todo_create"
    assert body["pending_approval"]["calls"][0]["arguments"] == {"title": "确认年假"}

    call = graph.ainvoke_calls[0]
    assert call["config"] == {"configurable": {"thread_id": "demo:t-1"}}
    state = call["input"]
    assert state["owner_id"] == "demo"
    assert state["thread_id"] == "demo:t-1"
    assert state["max_steps"] == agent_app.state.settings.agent_max_steps


async def test_agent_run_conflict_validation_and_auth(agent_app: FastAPI) -> None:
    """等待审批的线程不能重复发起（409）；缺令牌 401；参数越权/非法 400；无图 503。"""

    headers = bearer_headers(agent_app)
    async with _client(agent_app) as client:
        # 没注入 agent_graph：503，且不泄露内部细节
        missing = await client.post(
            "/v1/agent/runs", headers=headers, json={"thread_id": "t-1", "message": "hi"}
        )
        assert missing.status_code == 503
        assert missing.json()["error"]["code"] == "SERVICE_DEGRADED"

        graph = _FakeGraph([_pending_snapshot()])
        agent_app.state.agent_graph = graph

        no_token = await client.post("/v1/agent/runs", json={"thread_id": "t-1", "message": "hi"})
        assert no_token.status_code == 401

        conflict = await client.post(
            "/v1/agent/runs", headers=headers, json={"thread_id": "t-1", "message": "hi"}
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "CONFLICT"

        bad_thread = await client.post(
            "/v1/agent/runs", headers=headers, json={"thread_id": "t:1", "message": "hi"}
        )
        blank_message = await client.post(
            "/v1/agent/runs", headers=headers, json={"thread_id": "t-1", "message": "   "}
        )
        extra_owner = await client.post(
            "/v1/agent/runs",
            headers=headers,
            json={"thread_id": "t-1", "message": "hi", "owner_id": "other"},
        )

    for response in (bad_thread, blank_message, extra_owner):
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "INVALID_ARGUMENT"
    assert graph.ainvoke_calls == []


async def test_approval_resumes_with_command_and_returns_completed(
    agent_app: FastAPI,
) -> None:
    """提交批准：路由用 Command(resume=恢复值) 续跑，返回 completed 与最终回答。"""

    graph = _FakeGraph([_pending_snapshot(), _completed_snapshot()])
    agent_app.state.agent_graph = graph
    headers = bearer_headers(agent_app)

    async with _client(agent_app) as client:
        response = await client.post(
            "/v1/agent/runs/t-1/approval",
            headers=headers,
            json={"approved": True, "reason": "同意"},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["final_answer"] == "已为你创建待办。"
    assert body["tools_used"] == ["todo_create"]
    assert body["pending_approval"] is None

    assert len(graph.ainvoke_calls) == 1
    graph_input = graph.ainvoke_calls[0]["input"]
    assert isinstance(graph_input, Command)
    assert getattr(graph_input, "resume", None) == {"approved": True, "reason": "同意"}
    assert graph.ainvoke_calls[0]["config"] == {"configurable": {"thread_id": "demo:t-1"}}


async def test_approval_returns_404_and_409(agent_app: FastAPI) -> None:
    """审批接口：未知线程 404；不在等待审批的线程 409；状态查询 404 / 200 正确。"""

    headers = bearer_headers(agent_app)
    async with _client(agent_app) as client:
        agent_app.state.agent_graph = _FakeGraph([_FakeSnapshot()])
        unknown = await client.post(
            "/v1/agent/runs/t-1/approval", headers=headers, json={"approved": True}
        )
        assert unknown.status_code == 404
        assert unknown.json()["error"]["code"] == "NOT_FOUND"
        unknown_state = await client.get("/v1/agent/runs/t-1", headers=headers)
        assert unknown_state.status_code == 404

        agent_app.state.agent_graph = _FakeGraph([_completed_snapshot()])
        not_waiting = await client.post(
            "/v1/agent/runs/t-1/approval", headers=headers, json={"approved": True}
        )
        assert not_waiting.status_code == 409
        assert not_waiting.json()["error"]["code"] == "CONFLICT"
        state_response = await client.get("/v1/agent/runs/t-1", headers=headers)
        assert state_response.status_code == 200
        assert state_response.json()["status"] == "completed"


async def test_audit_endpoint_returns_only_current_user_records(
    agent_app: FastAPI, audit_engine: AsyncEngine
) -> None:
    """审计接口：只返回当前用户记录，支持按客户端线程过滤，未认证 401。"""

    store = AuditStore(audit_engine)
    await store.record(
        request_id="req-1",
        thread_id="demo:t-1",
        user_id="demo",
        call_id="c1",
        tool_name="todo_create",
        tool_tier="write",
        arguments={"title": "确认年假"},
        decision="approved",
        reason="同意",
    )
    await store.record(
        request_id="req-2",
        thread_id="other:t-1",
        user_id="other",
        call_id="c2",
        tool_name="todo_create",
        tool_tier="write",
        arguments={"title": "别人的"},
        decision="approved",
    )
    agent_app.state.agent_audit = store
    headers = bearer_headers(agent_app)

    async with _client(agent_app) as client:
        response = await client.get("/v1/agent/audit", headers=headers)
        filtered = await client.get("/v1/agent/audit?thread_id=t-1", headers=headers)
        empty = await client.get("/v1/agent/audit?thread_id=t-2", headers=headers)
        no_token = await client.get("/v1/agent/audit")

    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert items[0]["tool_name"] == "todo_create"
    assert items[0]["tool_tier"] == "write"
    assert items[0]["arguments"] == {"title": "确认年假"}
    assert items[0]["decision"] == "approved"
    assert items[0]["thread_id"] == "demo:t-1"
    assert len(filtered.json()["items"]) == 1
    assert empty.json()["items"] == []
    assert no_token.status_code == 401


async def test_memory_endpoints_put_list_recall_delete(
    agent_app: FastAPI, audit_engine: AsyncEngine
) -> None:
    """长期记忆接口：写入、列表、语义召回、删除（含幂等删除）全链路。"""

    qdrant = AsyncQdrantClient(":memory:")
    service = UserMemoryService(
        audit_engine,
        qdrant,
        _FakeEmbedder(),  # type: ignore[arg-type]
        collection_name="route_agent_memory",
        top_k=3,
    )
    agent_app.state.agent_memory = service
    headers = bearer_headers(agent_app)
    try:
        async with _client(agent_app) as client:
            put = await client.put(
                "/v1/agent/memories/reply_style",
                headers=headers,
                json={"content": "回答先给结论并保持简洁"},
            )
            listed = await client.get("/v1/agent/memories", headers=headers)
            recall = await client.get(
                "/v1/agent/memories/recall",
                headers=headers,
                params={"query": "回答要简洁"},
            )
            deleted = await client.delete("/v1/agent/memories/reply_style", headers=headers)
            deleted_again = await client.delete("/v1/agent/memories/reply_style", headers=headers)
            empty_recall = await client.get(
                "/v1/agent/memories/recall",
                headers=headers,
                params={"query": "回答要简洁"},
            )
    finally:
        await qdrant.close()

    assert put.status_code == 200
    assert put.json()["memory_key"] == "reply_style"
    assert put.json()["content"] == "回答先给结论并保持简洁"
    assert [item["memory_key"] for item in listed.json()["items"]] == ["reply_style"]
    recall_items = recall.json()["items"]
    assert recall_items and recall_items[0]["memory_key"] == "reply_style"
    assert deleted.json() == {"memory_key": "reply_style", "deleted": True}
    assert deleted_again.json() == {"memory_key": "reply_style", "deleted": False}
    assert empty_recall.json()["items"] == []


async def test_memory_endpoints_return_503_when_not_wired(agent_app: FastAPI) -> None:
    """长期记忆服务未装配时接口返回 503，不暴露内部堆栈。"""

    headers = bearer_headers(agent_app)
    async with _client(agent_app) as client:
        response = await client.get("/v1/agent/memories", headers=headers)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_DEGRADED"
