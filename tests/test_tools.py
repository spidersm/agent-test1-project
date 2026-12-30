# 文件：tests/test_tools.py
"""工具注册表与 kb_search / todo_create 的单元测试（不访问网络、数据库或真实模型）。

覆盖：
    1) 装饰器注册：自动推导参数模型与 JSON Schema，重名/非法名称/签名错误直接报错；
    2) 执行：成功、非法 JSON、Pydantic 二次校验失败、未知工具、业务错误、系统异常脱敏、超时、
        单轮调用上限；
    3) kb_search：只读分级、owner_id 强制权限、doc_ids 过滤、空结果、长文本截断；
    4) todo_create：写分级、owner_id 取自上下文、参数校验、同用户可见/不同用户隔离；
    5) 脚本化假模型：选对工具、缺参追问、工具返回参数错误后换参数重试；
    6) DeepSeekClient：tools/tool_choice 透传与 tool_calls 解析，以及不传工具时旧调用形状不变。
"""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ConfigDict, Field

from app.agent.tools.kb_search import (
    KB_SEARCH_MAX_CONTEXT_CHARS,
    KB_SEARCH_SNIPPET_CHARS,
    register_kb_search,
)
from app.agent.tools.registry import (
    MAX_CALLS_PER_TURN,
    ToolBusinessError,
    ToolContext,
    ToolRegistry,
    ToolStatus,
    ToolTier,
)
from app.agent.tools.todo_create import InMemoryTodoStore, register_todo_create
from app.core.config import Settings
from app.llm.client import ChatResult, DeepSeekClient, ToolCall
from app.llm.keyring import KeyPurpose
from app.llm.usage import TokenUsage
from app.rag.retriever import RetrievalFilter, RetrievalResult, RetrievedChunk


class _EchoArgs(BaseModel):
    """测试用参数模型：一个必填文本字段。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1, description="要回显的文本")


def _make_registry() -> tuple[ToolRegistry, list[dict[str, Any]]]:
    """构造带 echo / boom 两个测试工具的注册表。

    参数：
        无。

    返回：
        (registry, calls)：calls 记录处理器实际收到的调用参数。
    """

    registry = ToolRegistry()
    calls: list[dict[str, Any]] = []

    @registry.tool(name="echo", description="回显输入文本", tier=ToolTier.READ_ONLY, timeout_s=1.0)
    async def echo(args: _EchoArgs, ctx: ToolContext) -> dict[str, Any]:
        """回显 text，并记录上下文里的 owner_id。"""

        calls.append({"tool": "echo", "text": args.text, "owner_id": ctx.owner_id})
        return {"echo": args.text}

    @registry.tool(
        name="boom", description="按输入抛业务错误或系统异常", tier=ToolTier.WRITE, timeout_s=1.0
    )
    async def boom(args: _EchoArgs, ctx: ToolContext) -> dict[str, Any]:
        """text=business 抛业务错误，其余抛系统异常。"""

        calls.append({"tool": "boom", "text": args.text})
        if args.text == "business":
            raise ToolBusinessError("该文本属于业务错误")
        raise RuntimeError("secret-internal-detail")

    return registry, calls


def _chunk(text: str = "年假按累计工作年限计算：满 1 年不满 10 年 5 天。") -> RetrievedChunk:
    """构造一条用于 kb_search 测试的检索片段。

    参数：
        text: 片段正文。

    返回：
        RetrievedChunk。
    """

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
        text=text,
        vector_score=0.91,
        rerank_score=0.87,
    )


class _FakeRetriever:
    """记录调用参数并返回预置片段的假检索器。"""

    def __init__(self, chunks: tuple[RetrievedChunk, ...] = ()) -> None:
        """保存预置片段并初始化调用记录。

        参数：
            chunks: 每次 retrieve 返回的 chunks。

        返回：
            无。

        异常：
            无。

        作用：
            让 kb_search 测试不依赖 Qdrant 与本地模型。
        """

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
        """记录入参并返回预置结果。

        参数：
            query: 检索词。
            owner_id: 调用者身份。
            filters: 结构化过滤。
            history: 对话历史（本假实现不用）。
            max_context_chars: 上下文字符预算。

        返回：
            RetrievalResult，候选/重排/最终 chunks 都取预置值。

        异常：
            无。

        作用：
            断言 kb_search 是否把 owner_id、过滤条件与预算原样传给检索器。
        """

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
    """构造脚本化模型的一次回复。

    参数：
        content: 助手文本。
        tool_calls: 模型请求的工具调用。

    返回：
        ChatResult。
    """

    return ChatResult(
        content=content,
        model="deepseek-flash",
        key_alias="dev",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
        cost_cny=Decimal("0"),
        latency_ms=1,
        tool_calls=tool_calls,
    )


class _ScriptedLLM:
    """按脚本依次返回 ChatResult 的假模型，并记录每次收到的消息与 tools。"""

    def __init__(self, replies: list[ChatResult]) -> None:
        """保存回复脚本。

        参数：
            replies: 依次返回的 ChatResult。

        返回：
            无。

        异常：
            无。

        作用：
            在测试里稳定模拟“模型选工具 / 追问 / 改参数重试”。
        """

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
        """记录入参并弹出下一条脚本回复。

        参数：
            messages: 当前消息列表。
            purpose: Key 用途（本假实现不用）。
            temperature: 采样温度（本假实现不用）。
            response_format: JSON 模式（本假实现不用）。
            tools: 本轮可用的工具定义。
            tool_choice: 工具选择策略（本假实现不用）。

        返回：
            下一条 ChatResult。

        异常：
            AssertionError: 脚本已耗尽仍在被调用时抛出，暴露循环未收敛。

        作用：
            让测试断言模型每轮看到的消息与工具列表。
        """

        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._replies:
            raise AssertionError("脚本化模型回复已耗尽")
        return self._replies.pop(0)


async def _run_scripted(
    llm: _ScriptedLLM,
    registry: ToolRegistry,
    *,
    context: ToolContext,
    user_message: str = "你好",
    max_steps: int = 4,
) -> tuple[str, list[dict[str, Any]]]:
    """用脚本化模型跑一遍最小的 Function Calling 循环（3.2 的图会接管这件事）。

    参数：
        llm: 假模型。
        registry: 工具注册表。
        context: 工具执行上下文。
        user_message: 用户问题。
        max_steps: 最大循环步数。

    返回：
        (最终文本, 最终消息列表)。

    异常：
        AssertionError: 超过 max_steps 仍未得到无工具调用的回复时抛出。

    作用：
        验证“模型发起 tool_calls → 执行 → 把 tool 消息回传 → 模型给出最终回答”的闭环。
    """

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_message}]
    for _ in range(max_steps):
        reply = await llm.chat(
            messages,
            purpose=KeyPurpose.DEV,
            temperature=0.0,
            tools=registry.openai_tools(),
        )
        if not reply.tool_calls:
            return reply.content, messages
        messages.append(
            {
                "role": "assistant",
                "content": reply.content,
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments_json},
                    }
                    for call in reply.tool_calls
                ],
            }
        )
        for call in reply.tool_calls:
            result = await registry.execute(call, context=context)
            messages.append(result.to_tool_message())
    raise AssertionError("脚本化模型在最大步数内没有产出最终回答")


def _client_settings() -> Settings:
    """构造 test 环境配置（只给 dev Key，重试 0 次）。

    参数：
        无。

    返回：
        Settings 实例。
    """

    return Settings(
        _env_file=None,
        app_env="test",
        deepseek_api_key_dev="sk-dev-1111",
        deepseek_max_retries=0,
        deepseek_timeout_connect_s=1.0,
        deepseek_timeout_read_s=2.0,
        deepseek_timeout_total_s=5.0,
    )


def _tool_completion() -> ChatCompletion:
    """构造一个带 tool_calls 的 ChatCompletion 响应。

    参数：
        无。

    返回：
        SDK 的 ChatCompletion 模型。
    """

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-tools",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "kb_search",
                                    "arguments": '{"query": "年假"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 10,
            },
        }
    )


def _plain_completion(content: str = "好的") -> ChatCompletion:
    """构造一个普通文本 ChatCompletion 响应。

    参数：
        content: 助手文本。

    返回：
        SDK 的 ChatCompletion 模型。
    """

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-plain",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 10,
            },
        }
    )


class _ToolRequest:
    """记录 _request 收到的工具参数并返回预置响应的假实现。"""

    def __init__(self, completion: ChatCompletion) -> None:
        """保存预置响应。

        参数：
            completion: 要返回的 ChatCompletion。

        返回：
            无。

        异常：
            无。

        作用：
            让 client.chat 的 tools 透传逻辑可测而不发 HTTP。
        """

        self._completion = completion
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        key: Any,
        messages: Any,
        temperature: float,
        response_format: Any = None,
        *,
        tools: Any = None,
        tool_choice: Any = None,
    ) -> ChatCompletion:
        """记录入参并返回预置响应。

        参数：
            key: 本次 Key（本假实现不用）。
            messages: 消息列表（本假实现不用）。
            temperature: 温度（本假实现不用）。
            response_format: 响应格式。
            tools: 工具定义列表。
            tool_choice: 工具选择策略。

        返回：
            预置的 ChatCompletion。

        异常：
            无。

        作用：
            断言 tools/tool_choice 是否被原样传给 _request。
        """

        self.calls.append(
            {"tools": tools, "tool_choice": tool_choice, "response_format": response_format}
        )
        return self._completion


class _LegacyRequest:
    """只接受旧参数形状（4 个位置参数）的假 _request，验证不传工具时调用形状不变。"""

    async def __call__(
        self,
        key: Any,
        messages: Any,
        temperature: float,
        response_format: Any = None,
    ) -> ChatCompletion:
        """直接返回普通文本响应。

        参数：
            key: 本次 Key（本假实现不用）。
            messages: 消息列表（本假实现不用）。
            temperature: 温度（本假实现不用）。
            response_format: 响应格式（本假实现不用）。

        返回：
            普通文本 ChatCompletion。

        异常：
            无。

        作用：
            如果 chat() 在不传工具时多传了 tools/tool_choice 关键字，这里会直接 TypeError。
        """

        return _plain_completion()


def test_registry_generates_openai_tool_schema_from_args_model() -> None:
    """装饰器应从参数模型自动生成 tools 定义与 parameters JSON Schema。"""

    registry, _ = _make_registry()

    tools = registry.openai_tools()

    assert [item["function"]["name"] for item in tools] == ["echo", "boom"]
    assert tools[0]["type"] == "function"
    echo = tools[0]["function"]
    assert echo["description"] == "回显输入文本"
    params = echo["parameters"]
    assert params["type"] == "object"
    assert params["required"] == ["text"]
    text_schema = params["properties"]["text"]
    assert text_schema["type"] == "string"
    assert text_schema["minLength"] == 1
    assert text_schema["description"] == "要回显的文本"
    assert registry.tool_names() == ("echo", "boom")
    assert registry.get_spec("boom").tier is ToolTier.WRITE


def test_registry_rejects_duplicate_invalid_metadata_and_bad_handlers() -> None:
    """重名、非法名称/描述/超时、非 async 与签名不符都必须在注册阶段失败。"""

    registry, _ = _make_registry()

    with pytest.raises(ValueError):

        @registry.tool(name="echo", description="重复注册", tier=ToolTier.READ_ONLY)
        async def duplicate_echo(args: _EchoArgs, ctx: ToolContext) -> dict[str, Any]:
            return {}

    with pytest.raises(ValueError):
        registry.tool(name="Bad Name", description="非法名称", tier=ToolTier.READ_ONLY)
    with pytest.raises(ValueError):
        registry.tool(name="ok_name", description="   ", tier=ToolTier.READ_ONLY)
    with pytest.raises(ValueError):
        registry.tool(
            name="ok_name", description="超时非法", tier=ToolTier.READ_ONLY, timeout_s=0.0
        )

    with pytest.raises(TypeError):

        @registry.tool(name="missing_ctx", description="缺少 ctx", tier=ToolTier.READ_ONLY)
        async def missing_ctx(args: _EchoArgs) -> dict[str, Any]:
            return {}

    with pytest.raises(TypeError):

        @registry.tool(name="wrong_ctx", description="ctx 注解错误", tier=ToolTier.READ_ONLY)
        async def wrong_ctx(args: _EchoArgs, ctx: str) -> dict[str, Any]:
            return {}

    def sync_handler(args: _EchoArgs, ctx: ToolContext) -> dict[str, Any]:
        """同步处理器，必须被拒绝。"""

        return {}

    with pytest.raises(TypeError):
        registry.tool(name="sync_tool", description="同步处理器", tier=ToolTier.READ_ONLY)(
            sync_handler
        )


async def test_execute_success_returns_ok_and_tool_message() -> None:
    """正常执行：返回 ok 结果、记录耗时，并能转成标准 tool 消息。"""

    registry, calls = _make_registry()
    context = ToolContext(owner_id="demo", request_id="req-1")

    result = await registry.execute(
        ToolCall(id="call-1", name="echo", arguments_json='{"text": "你好"}'),
        context=context,
    )

    assert result.status is ToolStatus.OK
    assert result.call_id == "call-1"
    assert result.tool_name == "echo"
    assert result.duration_ms >= 0
    assert json.loads(result.content) == {"ok": True, "data": {"echo": "你好"}}
    assert result.to_tool_message() == {
        "role": "tool",
        "tool_call_id": "call-1",
        "content": result.content,
    }
    assert calls == [{"tool": "echo", "text": "你好", "owner_id": "demo"}]


async def test_execute_unknown_tool_returns_business_error_with_available_names() -> None:
    """未知工具应返回可让模型改正的业务错误，并列出可用工具。"""

    registry, _ = _make_registry()

    result = await registry.execute(
        ToolCall(id="call-x", name="nope", arguments_json="{}"),
        context=ToolContext(owner_id="demo"),
    )

    payload = json.loads(result.content)
    assert result.status is ToolStatus.BUSINESS_ERROR
    assert result.call_id == "call-x"
    assert payload["ok"] is False
    assert payload["error_type"] == "business_error"
    assert "nope" in payload["message"]
    assert "echo" in payload["message"] and "boom" in payload["message"]


async def test_execute_invalid_json_and_non_object_arguments() -> None:
    """非法 JSON 与不是对象的参数都回传业务错误，不进入处理器。"""

    registry, calls = _make_registry()
    context = ToolContext(owner_id="demo")

    broken = await registry.execute(
        ToolCall(id="c1", name="echo", arguments_json="{not-json"),
        context=context,
    )
    non_object = await registry.execute(
        ToolCall(id="c2", name="echo", arguments_json="[1, 2]"),
        context=context,
    )

    assert json.loads(broken.content)["error_type"] == "business_error"
    assert "JSON" in json.loads(broken.content)["message"]
    assert "对象" in json.loads(non_object.content)["message"]
    assert calls == []


async def test_execute_pydantic_validation_error_returns_field_hints() -> None:
    """二次校验失败：把字段级问题回传模型，且多余字段（如 owner_id）被拒绝。"""

    registry, calls = _make_registry()
    context = ToolContext(owner_id="demo")

    missing = await registry.execute(
        ToolCall(id="c1", name="echo", arguments_json="{}"),
        context=context,
    )
    extra = await registry.execute(
        ToolCall(id="c2", name="echo", arguments_json='{"text": "hi", "owner_id": "evil"}'),
        context=context,
    )

    missing_payload = json.loads(missing.content)
    extra_payload = json.loads(extra.content)
    assert missing.status is ToolStatus.BUSINESS_ERROR
    assert "text" in missing_payload["message"]
    assert extra.status is ToolStatus.BUSINESS_ERROR
    assert "owner_id" in extra_payload["message"]
    assert calls == []


async def test_execute_business_error_message_is_passed_to_model() -> None:
    """ToolBusinessError 的消息原样回传模型，并附 hint。"""

    registry, _ = _make_registry()

    result = await registry.execute(
        ToolCall(id="c1", name="boom", arguments_json='{"text": "business"}'),
        context=ToolContext(owner_id="demo"),
    )

    payload = json.loads(result.content)
    assert result.status is ToolStatus.BUSINESS_ERROR
    assert payload["ok"] is False
    assert payload["message"] == "该文本属于业务错误"
    assert payload["hint"]


async def test_execute_unexpected_exception_is_sanitized_system_error() -> None:
    """未预期异常：回传脱敏系统错误，内部细节只进日志。"""

    registry, _ = _make_registry()

    result = await registry.execute(
        ToolCall(id="c1", name="boom", arguments_json='{"text": "boom"}'),
        context=ToolContext(owner_id="demo"),
    )

    payload = json.loads(result.content)
    assert result.status is ToolStatus.SYSTEM_ERROR
    assert payload["error_type"] == "system_error"
    assert payload["message"] == "工具暂时不可用"
    assert "secret-internal-detail" not in result.content


async def test_execute_timeout_returns_system_error() -> None:
    """处理器超过 timeout_s 被杀掉取消，返回超时的系统错误。"""

    registry = ToolRegistry()

    @registry.tool(name="slow", description="超时测试工具", tier=ToolTier.READ_ONLY, timeout_s=0.01)
    async def slow(args: _EchoArgs, ctx: ToolContext) -> dict[str, Any]:
        """睡 1 秒，必然超过 0.01 秒超时。"""

        await asyncio.sleep(1)
        return {"done": True}

    result = await registry.execute(
        ToolCall(id="c1", name="slow", arguments_json='{"text": "x"}'),
        context=ToolContext(owner_id="demo"),
    )

    payload = json.loads(result.content)
    assert result.status is ToolStatus.SYSTEM_ERROR
    assert "超时" in payload["message"]


async def test_execute_calls_enforces_max_calls_per_turn() -> None:
    """单轮超过 max_calls 的调用不执行，返回业务错误；默认上限为常量 4。"""

    registry, calls = _make_registry()
    context = ToolContext(owner_id="demo")
    tool_calls = [
        ToolCall(id=f"c{index}", name="echo", arguments_json='{"text": "x"}') for index in range(3)
    ]

    results = await registry.execute_calls(tool_calls, context=context, max_calls=2)

    assert [item.status for item in results] == [
        ToolStatus.OK,
        ToolStatus.OK,
        ToolStatus.BUSINESS_ERROR,
    ]
    payload = json.loads(results[2].content)
    assert results[2].call_id == "c2"
    assert "最多" in payload["message"] or "超过" in payload["message"]
    assert len(calls) == 2
    assert MAX_CALLS_PER_TURN == 4
    with pytest.raises(ValueError):
        await registry.execute_calls(tool_calls, context=context, max_calls=0)


def test_tool_context_rejects_blank_owner_id() -> None:
    """上下文里的 owner_id 不能为空白，避免无身份的调用进入工具。"""

    with pytest.raises(ValueError):
        ToolContext(owner_id="   ")


async def test_kb_search_passes_owner_and_returns_compact_results() -> None:
    """kb_search：owner_id 来自上下文，返回片段字段紧凑且不含调参分数，超长文本被截断。"""

    registry = ToolRegistry()
    long_text = "很" * (KB_SEARCH_SNIPPET_CHARS + 50)
    retriever = _FakeRetriever((_chunk(long_text),))
    register_kb_search(registry, retriever)  # type: ignore[arg-type]

    result = await registry.execute(
        ToolCall(id="c1", name="kb_search", arguments_json='{"query": " 年假有几天？ "}'),
        context=ToolContext(owner_id="demo"),
    )

    assert registry.get_spec("kb_search").tier is ToolTier.READ_ONLY
    assert retriever.calls[0]["owner_id"] == "demo"
    assert retriever.calls[0]["query"] == "年假有几天？"
    assert retriever.calls[0]["filters"] is None
    assert retriever.calls[0]["max_context_chars"] == KB_SEARCH_MAX_CONTEXT_CHARS
    payload = json.loads(result.content)
    assert payload["ok"] is True
    data = payload["data"]
    assert data["count"] == 1
    item = data["results"][0]
    assert item["doc_id"] == "hr_leave"
    assert item["title"] == "员工假勤管理办法"
    assert item["page"] == 2
    assert item["heading_path"] == ["员工假勤管理办法", "年假标准"]
    assert len(item["text"]) == KB_SEARCH_SNIPPET_CHARS
    assert "vector_score" not in item and "rerank_score" not in item


async def test_kb_search_passes_doc_ids_filter() -> None:
    """kb_search 的 doc_ids 会去空白后转成 RetrievalFilter(doc_ids=...)。"""

    registry = ToolRegistry()
    retriever = _FakeRetriever((_chunk(),))
    register_kb_search(registry, retriever)  # type: ignore[arg-type]

    await registry.execute(
        ToolCall(
            id="c1",
            name="kb_search",
            arguments_json='{"query": "报销时限", "doc_ids": [" expense_travel "]}',
        ),
        context=ToolContext(owner_id="demo"),
    )

    filters = retriever.calls[0]["filters"]
    assert filters == RetrievalFilter(doc_ids=("expense_travel",))


async def test_kb_search_empty_results_and_invalid_args() -> None:
    """没有命中时返回空列表；空白 query / doc_ids 空白项被参数校验挡下。"""

    registry = ToolRegistry()
    retriever = _FakeRetriever(())
    register_kb_search(registry, retriever)  # type: ignore[arg-type]
    context = ToolContext(owner_id="demo")

    empty = await registry.execute(
        ToolCall(id="c1", name="kb_search", arguments_json='{"query": "食堂菜单"}'),
        context=context,
    )
    blank_query = await registry.execute(
        ToolCall(id="c2", name="kb_search", arguments_json='{"query": "   "}'),
        context=context,
    )
    blank_doc = await registry.execute(
        ToolCall(
            id="c3",
            name="kb_search",
            arguments_json='{"query": "报销", "doc_ids": ["  "]}',
        ),
        context=context,
    )

    assert json.loads(empty.content)["data"] == {
        "query": "食堂菜单",
        "results": [],
        "count": 0,
    }
    assert blank_query.status is ToolStatus.BUSINESS_ERROR
    assert "query" in json.loads(blank_query.content)["message"]
    assert blank_doc.status is ToolStatus.BUSINESS_ERROR
    assert "doc_ids" in json.loads(blank_doc.content)["message"]


async def test_todo_create_uses_context_owner_and_is_write_tier() -> None:
    """todo_create：WRITE 分级、owner_id 取自上下文、标题去空白、每次生成不同 ID。"""

    registry = ToolRegistry()
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    context = ToolContext(owner_id="demo")

    first = await registry.execute(
        ToolCall(
            id="c1",
            name="todo_create",
            arguments_json='{"title": " 明天前交周报 ", "priority": "high",'
            ' "due_date": "2027-01-08"}',
        ),
        context=context,
    )
    second = await registry.execute(
        ToolCall(id="c2", name="todo_create", arguments_json='{"title": "预约体检"}'),
        context=context,
    )

    assert registry.get_spec("todo_create").tier is ToolTier.WRITE
    payload = json.loads(first.content)
    todo = payload["data"]["todo"]
    assert todo["title"] == "明天前交周报"
    assert todo["owner_id"] == "demo"
    assert todo["priority"] == "high"
    assert todo["due_date"] == "2027-01-08"
    assert todo["status"] == "pending"
    assert todo["id"].startswith("todo-")
    second_todo = json.loads(second.content)["data"]["todo"]
    assert second_todo["id"] != todo["id"]
    assert second_todo["priority"] == "medium"
    assert second_todo["due_date"] is None
    items = await store.list_for_owner("demo")
    assert [item["id"] for item in items] == [todo["id"], second_todo["id"]]
    assert await store.list_for_owner("other") == []


async def test_todo_create_rejects_bad_args() -> None:
    """todo_create：空标题、非法日期、非法优先级与伪造 owner_id 都被拒绝。"""

    registry = ToolRegistry()
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    context = ToolContext(owner_id="demo")
    bad_arguments = [
        ('{"title": "   "}', "title"),
        ('{"title": "交周报", "due_date": "2027-02-30"}', "due_date"),
        ('{"title": "交周报", "due_date": "2027/01/08"}', "due_date"),
        ('{"title": "交周报", "priority": "urgent"}', "priority"),
        ('{"title": "交周报", "owner_id": "evil"}', "owner_id"),
    ]

    for index, (arguments, field) in enumerate(bad_arguments):
        result = await registry.execute(
            ToolCall(id=f"c{index}", name="todo_create", arguments_json=arguments),
            context=context,
        )
        assert result.status is ToolStatus.BUSINESS_ERROR, arguments
        assert field in json.loads(result.content)["message"], arguments

    assert await store.list_for_owner("demo") == []
    assert await store.list_for_owner("evil") == []


async def test_function_calling_loop_selects_kb_search_and_feeds_result_back() -> None:
    """模型在查资料与建待办之间选择 kb_search；工具结果以 tool 消息回传后模型给出回答。"""

    registry = ToolRegistry()
    retriever = _FakeRetriever((_chunk(),))
    register_kb_search(registry, retriever)  # type: ignore[arg-type]
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_kb",
                        name="kb_search",
                        arguments_json='{"query": "年假天数"}',
                    ),
                ),
            ),
            _reply("年假按累计工作年限计算：满 1 年不满 10 年 5 天。"),
        ]
    )

    content, messages = await _run_scripted(
        llm, registry, context=ToolContext(owner_id="demo"), user_message="年假有几天？"
    )

    assert "年假" in content
    assert retriever.calls[0]["owner_id"] == "demo"
    assert retriever.calls[0]["query"] == "年假天数"
    assert await store.list_for_owner("demo") == []
    assert [item["function"]["name"] for item in llm.calls[0]["tools"]] == [
        "kb_search",
        "todo_create",
    ]
    tool_messages = [message for message in messages if message.get("role") == "tool"]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == "call_kb"
    assert "年假" in tool_messages[0]["content"]
    assert llm.calls[1]["messages"][-1]["role"] == "tool"


async def test_function_calling_loop_selects_todo_create_for_write_request() -> None:
    """用户明确要建待办时模型选择 todo_create，结果回传后模型确认创建成功。"""

    registry = ToolRegistry()
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    llm = _ScriptedLLM(
        [
            _reply(
                "",
                (
                    ToolCall(
                        id="call_todo",
                        name="todo_create",
                        arguments_json='{"title": "明天前交周报", "priority": "high"}',
                    ),
                ),
            ),
            _reply("已为你创建待办：明天前交周报。"),
        ]
    )

    content, messages = await _run_scripted(
        llm,
        registry,
        context=ToolContext(owner_id="demo"),
        user_message="帮我建个待办：明天前交周报",
    )

    assert "已为你创建待办" in content
    items = await store.list_for_owner("demo")
    assert len(items) == 1 and items[0]["title"] == "明天前交周报"
    tool_messages = [message for message in messages if message.get("role") == "tool"]
    assert tool_messages[0]["tool_call_id"] == "call_todo"
    assert json.loads(tool_messages[0]["content"])["ok"] is True


async def test_function_calling_loop_asks_follow_up_when_required_param_missing() -> None:
    """参数缺失时模型不调用工具而是追问，注册表不执行任何工具。"""

    registry = ToolRegistry()
    store = InMemoryTodoStore()
    register_todo_create(registry, store)
    llm = _ScriptedLLM([_reply("请问你想创建什么待办？")])

    content, messages = await _run_scripted(
        llm, registry, context=ToolContext(owner_id="demo"), user_message="帮我建个待办"
    )

    assert content == "请问你想创建什么待办？"
    assert len(llm.calls) == 1
    assert messages == [{"role": "user", "content": "帮我建个待办"}]
    assert await store.list_for_owner("demo") == []


async def test_function_calling_loop_retries_with_fixed_args_after_tool_error() -> None:
    """工具返回参数错误后，模型基于错误信息换参数重试并成功。"""

    registry = ToolRegistry()
    retriever = _FakeRetriever((_chunk(),))
    register_kb_search(registry, retriever)  # type: ignore[arg-type]
    llm = _ScriptedLLM(
        [
            _reply("", (ToolCall(id="c1", name="kb_search", arguments_json="{}"),)),
            _reply("", (ToolCall(id="c2", name="kb_search", arguments_json='{"query": "年假"}'),)),
            _reply("年假按累计工作年限计算。"),
        ]
    )

    content, messages = await _run_scripted(
        llm, registry, context=ToolContext(owner_id="demo"), user_message="年假有几天？"
    )

    assert content == "年假按累计工作年限计算。"
    assert len(llm.calls) == 3
    assert len(retriever.calls) == 1
    assert retriever.calls[0]["query"] == "年假"
    tool_messages = [message for message in messages if message.get("role") == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == ["c1", "c2"]
    first_payload = json.loads(tool_messages[0]["content"])
    assert first_payload["ok"] is False
    assert first_payload["error_type"] == "business_error"
    assert "query" in first_payload["message"]
    assert json.loads(tool_messages[1]["content"])["ok"] is True


async def test_chat_passes_tools_and_parses_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """DeepSeekClient.chat：tools/tool_choice 透传给 _request，响应 tool_calls 解析成 ToolCall。"""

    client = DeepSeekClient(_client_settings())
    fake = _ToolRequest(_tool_completion())
    monkeypatch.setattr(client, "_request", fake)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "kb_search",
                "description": "检索知识库",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    try:
        result = await client.chat(
            [{"role": "user", "content": "年假几天？"}],
            purpose=KeyPurpose.DEV,
            temperature=0.0,
            tools=tools,
            tool_choice="auto",
        )
    finally:
        await client.aclose()

    assert result.content == ""
    assert result.tool_calls == (
        ToolCall(id="call_1", name="kb_search", arguments_json='{"query": "年假"}'),
    )
    assert fake.calls[0]["tools"] == tools
    assert fake.calls[0]["tool_choice"] == "auto"


async def test_chat_without_tools_keeps_legacy_request_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不传工具时按原 4 个位置参数调用 _request，不额外带 tools/tool_choice 关键字。"""

    client = DeepSeekClient(_client_settings())
    monkeypatch.setattr(client, "_request", _LegacyRequest())
    try:
        result = await client.chat(
            [{"role": "user", "content": "你好"}],
            purpose=KeyPurpose.DEV,
            temperature=0.0,
        )
    finally:
        await client.aclose()

    assert result.content == "好的"
    assert result.tool_calls == ()
