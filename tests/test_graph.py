# 文件：tests/test_graph.py
"""LangGraph 状态机 Agent 的单元测试（不访问网络、真实 Redis 或模型）。

覆盖：
    1) 初始状态与构建参数校验；
    2) 无需工具的直答；
# [修改 L7-L8] 更新写操作审批说明 --modifies
    3) 需要两次工具调用（kb_search → todo_create）的完整 ReAct 循环（写操作经审批后继续）；
    4) 工具返回参数错误后，模型基于错误信息改参数重试；
    5) 达到 max_steps 时返回固定“未能完成”回答且不再执行工具；
    6) 静态中断（interrupt_before_tools）后同一 thread_id 续跑；
    7) astream(stream_mode="updates") 按节点产出更新。

说明：
    官方 AsyncRedisSaver 依赖 RedisJSON + RediSearch 模块，fakeredis 不模拟这两个模块，
    因此它的持久化与跨进程续跑由 5.5 的真实 Redis 8 冒烟脚本验证；本文件只测图逻辑。
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

# [新增 L28-L29] 导入 Command --modifies
from langgraph.types import Command

from app.agent.graph import build_agent_graph, build_thread_config
from app.agent.state import (
    AGENT_MAX_STEPS,
    AgentStatus,
    initial_agent_state,
    max_steps_answer,
)
from app.agent.tools.kb_search import register_kb_search
from app.agent.tools.registry import ToolRegistry
from app.agent.tools.todo_create import InMemoryTodoStore, register_todo_create
from app.llm.client import ChatResult, ToolCall
from app.llm.keyring import KeyPurpose
from app.llm.usage import TokenUsage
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
        """保存预置片段。"""

        self._chunks = chunks
        self.calls: list[dict[str, Any]] = []

    async def retrieve(
        self,
        query: str,
        *,
        owner_id: str,
        filters: RetrievalFilter | None = None,
        history: Any = (),
        max_context_chars: int | None = None,
    ) -> RetrievalResult:
        """记录入参并返回预置片段。"""

        self.calls.append(
            {
                "query": query,
                "owner_id": owner_id,
                "filters": filters,
                "max_context_chars": max_context_chars,
            }
        )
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
    """按脚本依次返回 ChatResult 的假模型，并记录每次收到的消息与 tools。"""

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


def _config(thread_id: str) -> dict[str, Any]:
    """构造测试用 thread 配置。"""

    return {"configurable": {"thread_id": thread_id}}


def _kb_registry(retriever: _FakeRetriever) -> ToolRegistry:
    """构造只注册 kb_search 的注册表。"""

    registry = ToolRegistry()
    register_kb_search(registry, retriever)
    return registry


def _kb_and_todo_registry(
    retriever: _FakeRetriever,
) -> tuple[ToolRegistry, InMemoryTodoStore]:
    """构造同时注册 kb_search 与 todo_create 的注册表。"""

    registry = _kb_registry(retriever)
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    return registry, store


def test_initial_state_and_build_validation() -> None:
    """初始状态字段齐全并做基础校验；图构建拒绝空工具表与非法 max_steps。"""

    state = initial_agent_state("  年假有几天？ ", owner_id=" demo ")
    assert state["owner_id"] == "demo"
    assert state["steps"] == 0
    assert state["max_steps"] == AGENT_MAX_STEPS == 6
    assert state["status"] == AgentStatus.RUNNING.value
    assert state["final_answer"] == ""
    assert state["tools_used"] == []
    assert len(state["messages"]) == 1
    first_message = state["messages"][0]
    assert isinstance(first_message, HumanMessage)
    assert first_message.content == "年假有几天？"

    with pytest.raises(ValueError):
        initial_agent_state("   ", owner_id="demo")
    with pytest.raises(ValueError):
        initial_agent_state("年假？", owner_id="  ")
    with pytest.raises(ValueError):
        initial_agent_state("年假？", owner_id="demo", max_steps=0)
    with pytest.raises(ValueError):
        max_steps_answer(0)
    assert "6 步" in max_steps_answer(6)
    with pytest.raises(ValueError):
        build_thread_config("  ")

    fake_llm = _ScriptedLLM([])
    with pytest.raises(ValueError):
        build_agent_graph(ToolRegistry(), fake_llm, purpose=KeyPurpose.DEV)
    registry = _kb_registry(_FakeRetriever())
    with pytest.raises(ValueError):
        build_agent_graph(registry, fake_llm, purpose=KeyPurpose.DEV, max_steps=0)


async def test_graph_answers_directly_without_tool_calls() -> None:
    """模型不调用工具时：一步完成，final_answer 为模型文本，状态为 completed。"""

    registry = _kb_registry(_FakeRetriever())
    llm = _ScriptedLLM([_reply("年假按累计工作年限划分。")])
    graph = build_agent_graph(registry, llm, checkpointer=InMemorySaver(), purpose=KeyPurpose.DEV)
    config = _config("thread-direct")

    result = await graph.ainvoke(
        initial_agent_state("年假怎么算？", owner_id="demo"), config=config
    )

    assert result["status"] == AgentStatus.COMPLETED.value
    assert result["final_answer"] == "年假按累计工作年限划分。"
    assert result["steps"] == 1
    assert result["tools_used"] == []
    assert len(llm.calls) == 1
    assert [item["function"]["name"] for item in llm.calls[0]["tools"]] == ["kb_search"]
    assert result["messages"][-1].content == "年假按累计工作年限划分。"
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ()


async def test_graph_runs_two_tool_calls_then_finishes() -> None:
    """需要两次工具调用：kb_search 查年假 → todo_create 建待办 → 模型给出最终回答。"""

    retriever = _FakeRetriever((_chunk(),))
    registry, store = _kb_and_todo_registry(retriever)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (ToolCall(id="call_1", name="kb_search", arguments_json='{"query": "年假"}'),),
            ),
            _reply(
                "",
                (
                    ToolCall(
                        id="call_2",
                        name="todo_create",
                        arguments_json='{"title": "确认年假天数", "priority": "high"}',
                    ),
                ),
            ),
            _reply("年假 5 天，已为你创建待办。"),
        ]
    )
    graph = build_agent_graph(registry, llm, checkpointer=InMemorySaver(), purpose=KeyPurpose.DEV)
    config = _config("thread-two-tools")

    # [修改 L257-L258] 先暂停在审批节点 --modifies
    await graph.ainvoke(
        initial_agent_state("帮我查年假天数并建个待办", owner_id="demo"), config=config
    )
    # [新增 L261-L270] 补充审批中断断言 --modifies

    # 3.3 起写操作（todo_create）必须在执行前过审批节点：第一次 ainvoke 停在审批
    pending = await graph.aget_state(config)
    assert pending.next == ("approval",)
    assert pending.values["tools_used"] == ["kb_search"]
    assert len(llm.calls) == 2
    assert await store.list_for_owner("demo") == []

    result = await graph.ainvoke(Command(resume={"approved": True}), config=config)

    assert result["status"] == AgentStatus.COMPLETED.value
    assert result["final_answer"] == "年假 5 天，已为你创建待办。"
    assert result["steps"] == 3
    assert result["tools_used"] == ["kb_search", "todo_create"]
    assert len(llm.calls) == 3
    assert len(retriever.calls) == 1
    assert retriever.calls[0]["query"] == "年假"
    assert retriever.calls[0]["owner_id"] == "demo"
    todos = await store.list_for_owner("demo")
    assert len(todos) == 1 and todos[0]["title"] == "确认年假天数"
    # Human + AI(tool_call) + Tool + AI(tool_call) + Tool + AI(final) = 6 条消息
    assert len(result["messages"]) == 6
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["call_1", "call_2"]
    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    assert [len(m.tool_calls) for m in ai_messages] == [1, 1, 0]
    # 第二轮模型调用应该已经看到第一条 tool 消息
    second_round_roles = [item["role"] for item in llm.calls[1]["messages"]]
    assert second_round_roles == ["system", "user", "assistant", "tool"]
    assert llm.calls[1]["messages"][-1]["tool_call_id"] == "call_1"
    snapshot = await graph.aget_state(config)
    assert snapshot.next == ()


async def test_graph_feeds_tool_error_back_and_model_retries() -> None:
    """工具返回参数错误后，模型基于 ToolMessage 里的 message 修正参数重试成功。"""

    retriever = _FakeRetriever((_chunk(),))
    registry = _kb_registry(retriever)
    llm = _ScriptedLLM(
        [
            _reply("", (ToolCall(id="c1", name="kb_search", arguments_json="{}"),)),
            _reply(
                "",
                (ToolCall(id="c2", name="kb_search", arguments_json='{"query": "年假"}'),),
            ),
            _reply("年假 5 天。"),
        ]
    )
    graph = build_agent_graph(registry, llm, checkpointer=InMemorySaver(), purpose=KeyPurpose.DEV)

    result = await graph.ainvoke(
        initial_agent_state("年假有几天？", owner_id="demo"), config=_config("thread-retry")
    )

    assert result["status"] == AgentStatus.COMPLETED.value
    assert result["steps"] == 3
    assert result["tools_used"] == ["kb_search", "kb_search"]
    assert len(retriever.calls) == 1 and retriever.calls[0]["query"] == "年假"
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["c1", "c2"]
    first_payload = json.loads(tool_messages[0].content)
    assert first_payload["ok"] is False
    assert first_payload["error_type"] == "business_error"
    assert "query" in first_payload["message"]
    assert json.loads(tool_messages[1].content)["ok"] is True


async def test_graph_max_steps_returns_explicit_unfinished_answer() -> None:
    """模型一直要调工具时，达到 max_steps 立即熔断，不再执行这一轮工具调用。"""

    retriever = _FakeRetriever((_chunk(),))
    registry = _kb_registry(retriever)
    llm = _ScriptedLLM(
        [
            _reply("", (ToolCall(id="c1", name="kb_search", arguments_json='{"query": "年假"}'),)),
            _reply("", (ToolCall(id="c2", name="kb_search", arguments_json='{"query": "报销"}'),)),
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        purpose=KeyPurpose.DEV,
        max_steps=2,
    )

    result = await graph.ainvoke(
        initial_agent_state("年假和报销怎么规定？", owner_id="demo", max_steps=2),
        config=_config("thread-max-steps"),
    )

    assert result["status"] == AgentStatus.MAX_STEPS.value
    assert result["steps"] == 2
    assert "未能完成" in result["final_answer"]
    assert "2 步" in result["final_answer"]
    assert len(llm.calls) == 2
    assert len(retriever.calls) == 1
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["c1"]
    assert result["messages"][-1].content == result["final_answer"]


async def test_graph_interrupt_before_tools_and_resume_same_thread() -> None:
    """静态中断：agent 发出工具调用后停在 tools 前；同 thread_id 再次调用续跑到完成。"""

    retriever = _FakeRetriever((_chunk(),))
    registry = _kb_registry(retriever)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_1",
                        name="kb_search",
                        arguments_json='{"query": "年假"}',
                    ),
                ),
            ),
            _reply("年假 5 天。"),
        ]
    )
    graph = build_agent_graph(
        registry,
        llm,
        checkpointer=InMemorySaver(),
        purpose=KeyPurpose.DEV,
        interrupt_before_tools=True,
    )
    config = _config("thread-interrupt")

    await graph.ainvoke(initial_agent_state("年假有几天？", owner_id="demo"), config=config)

    snapshot = await graph.aget_state(config)
    assert snapshot.next == ("tools",)
    assert snapshot.values["steps"] == 1
    assert retriever.calls == []
    assert not any(isinstance(m, ToolMessage) for m in snapshot.values["messages"])

    resumed = await graph.ainvoke(None, config=config)

    assert resumed["status"] == AgentStatus.COMPLETED.value
    assert resumed["final_answer"] == "年假 5 天。"
    assert resumed["tools_used"] == ["kb_search"]
    assert len(retriever.calls) == 1
    tool_messages = [m for m in resumed["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["call_1"]
    final_snapshot = await graph.aget_state(config)
    assert final_snapshot.next == ()


async def test_graph_astream_emits_node_level_updates() -> None:
    """astream(stream_mode="updates") 按节点产出更新，5.1 可据此映射 SSE 事件。"""

    retriever = _FakeRetriever((_chunk(),))
    registry = _kb_registry(retriever)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_1",
                        name="kb_search",
                        arguments_json='{"query": "年假"}',
                    ),
                ),
            ),
            _reply("年假 5 天。"),
        ]
    )
    graph = build_agent_graph(registry, llm, checkpointer=InMemorySaver(), purpose=KeyPurpose.DEV)
    config = _config("thread-stream")
    node_names: list[str] = []

    async for update in graph.astream(
        initial_agent_state("年假有几天？", owner_id="demo"),
        config=config,
        stream_mode="updates",
    ):
        node_names.extend(name for name in update if not name.startswith("__"))

    assert node_names == ["agent", "tools", "agent"]
    final_snapshot = await graph.aget_state(config)
    assert final_snapshot.values["status"] == AgentStatus.COMPLETED.value
    assert final_snapshot.values["final_answer"] == "年假 5 天。"
