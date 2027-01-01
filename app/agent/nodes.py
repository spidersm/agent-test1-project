# 文件：app/agent/nodes.py
"""LangGraph 图节点：agent 节点（调模型）与 tools 节点（执行工具），以及 agent 后的路由函数。

职责：
    make_agent_node：把 State.messages 转成 OpenAI 消息格式、
        带上 system 规则与 3.1 的 tools 定义调模型，
        把返回文本 / tool_calls 写回 State，并在达到 max_steps 时写入固定“未能完成”回答与终态；
    make_tools_node：取最后一条 AIMessage 的 tool_calls，用 ToolRegistry.execute_calls 执行，
        把结果转成 ToolMessage 写回 State 并累计 tools_used；
    route_after_agent：终态（completed / max_steps）走 END；含需审批工具走 approval，
        否则走 tools 继续 ReAct 循环。

边界：
    不做图结构与编译（graph.py）；审批中断本身在 approval.py，本文件只消费审批决定；
    不解析复杂多模态消息内容（本图只产生纯文本消息）；不持久化状态（由 checkpointer 负责）。

依赖：
    langchain_core.messages、openai.types.chat、app.agent.approval、app.agent.state、
    app.agent.tools.registry、app.llm.client / keyring / prompts、app.core.logging。
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Final, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from openai.types.chat import ChatCompletionMessageParam

from app.agent.approval import last_tool_calls, rejection_tool_content, requires_approval
from app.agent.state import APPROVAL_REJECTED, AgentState, AgentStatus, max_steps_answer
from app.agent.tools.registry import ToolContext, ToolRegistry
from app.core.logging import get_logger
from app.llm.client import DeepSeekClient, ToolCall
from app.llm.keyring import KeyPurpose
from app.llm.prompts import build_system_prompt

logger = get_logger(__name__)

# Agent 回答温度固定 0：工具选择与最终回答都要可复现，便于评测与排障
_AGENT_TEMPERATURE: Final[float] = 0.0

# 追加在基础 system prompt 末尾的 Agent 规则（顺序固定、无动态内容，保证前缀稳定）
_AGENT_SYSTEM_RULES: Final[tuple[str, ...]] = (
    "你可以调用提供的工具完成任务：需要公司制度、流程、规定类资料时调用 kb_search；"
    "用户明确要求创建待办时调用 todo_create。",
    "工具返回 ok=false 时，先读 message 与 hint 修正参数再试；无法修正就向用户说明，不要编造结果。",
    "回答用简洁中文，基于工具结果作答；没有依据时明确说明，不要编造。",
)
# 基础 prompt + Agent 规则在模块加载时拼好；每次请求复用同一个字符串以命中上下文缓存
_AGENT_SYSTEM_PROMPT: Final[str] = build_system_prompt(extra_rules=_AGENT_SYSTEM_RULES)

AgentNode = Callable[[AgentState], Awaitable[dict[str, Any]]]
ToolsNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


def make_agent_node(
    registry: ToolRegistry,
    llm: DeepSeekClient,
    *,
    purpose: KeyPurpose = KeyPurpose.ONLINE,
) -> AgentNode:
    """构造 agent 节点：一次模型决策（直接回答，或发起若干工具调用）。

    参数：
        registry: 3.1 的工具注册表；每次决策把 openai_tools() 传给模型。
        llm: 1.1/3.1 的模型客户端（chat 支持 tools / tool_choice 并返回 tool_calls）。
        purpose: 用哪类 Key；在线用 ONLINE，离线评测用 BATCH，本地脚本用 DEV。

    返回：
        异步节点函数 agent_node(state) -> 状态更新字典（messages / steps / 终态字段）。

    异常：
        ValueError: 构造时不会触发（registry 与 llm 的类型已约束）；
            运行期 llm.chat 抛出的 AppError 原样向上抛出，由调用方统一降级。

    作用：
        在达到 max_steps 的那一步仍收到 tool_calls 时，不再把调用交给 tools 节点，
        而是追加固定的“未能完成”回答并把 status 置为 max_steps，从图上熔断。
    """

    async def agent_node(state: AgentState) -> dict[str, Any]:
        """执行一步模型决策并写回状态。

        参数：
            state: 当前图状态；使用 messages / steps / max_steps，不修改 owner_id。

        返回：
            状态更新：messages 追加本次 AIMessage（可能再追加一条兜底 AIMessage）、
            steps 加 1；若结束则同时写 status 与 final_answer。

        异常：
            AppError: 模型调用失败（超时/降级/余额不足）时原样抛出。

        作用：
            把模型的 tool_calls 原样放进 AIMessage（LangChain 格式）供 tools 节点读取。
        """

        openai_messages = _build_openai_messages(state["messages"], state.get("memory_context", ""))
        result = await llm.chat(
            openai_messages,
            purpose=purpose,
            temperature=_AGENT_TEMPERATURE,
            tools=registry.openai_tools(),
            tool_choice="auto",
        )
        steps = int(state["steps"]) + 1

        if not result.tool_calls:
            reply = AIMessage(content=result.content)
            logger.info(
                "agent_node_completed",
                steps=steps,
                tool_call_count=0,
                key_alias=result.key_alias,
            )
            return {
                "messages": [reply],
                "steps": steps,
                "status": AgentStatus.COMPLETED.value,
                "final_answer": result.content,
            }

        tool_calls_payload = [
            {
                "name": call.name,
                "args": _parse_arguments(call.arguments_json),
                "id": call.id,
                "type": "tool_call",
            }
            for call in result.tool_calls
        ]
        # LangChain 的 tool_calls 是 TypedDict 列表；字面量类型由老版本类型存根无法精确匹配，
        # 运行时只要求 name/args/id/type 四个字段，这里统一交给 Any 避免把类型绑死在版本上
        reply = AIMessage(content=result.content, tool_calls=cast("Any", tool_calls_payload))

        if steps >= int(state["max_steps"]):
            fallback = max_steps_answer(int(state["max_steps"]))
            logger.warning(
                "agent_max_steps_reached",
                steps=steps,
                max_steps=state["max_steps"],
                tool_call_count=len(result.tool_calls),
            )
            return {
                "messages": [reply, AIMessage(content=fallback)],
                "steps": steps,
                "status": AgentStatus.MAX_STEPS.value,
                "final_answer": fallback,
            }

        logger.info(
            "agent_node_tool_calls",
            steps=steps,
            tool_call_count=len(result.tool_calls),
            key_alias=result.key_alias,
        )

        # 本轮工具调用里只要含 WRITE / DANGEROUS，路由就先进审批节点等人工决定
        needs_approval = any(requires_approval(registry, call.name) for call in result.tool_calls)
        return {
            "messages": [reply],
            "steps": steps,
            "needs_approval": needs_approval,
            "approval": "",
            "approval_reason": "",
        }

    return agent_node


def make_tools_node(registry: ToolRegistry) -> ToolsNode:
    """构造 tools 节点：执行最后一条 AIMessage 声明的全部工具调用。

    参数：
        registry: 3.1 的工具注册表；用 execute_calls 执行并强制单轮 4 个上限。

    返回：
        异步节点函数 tools_node(state) -> 状态更新字典（messages / tools_used）。

    异常：
        无（构造时）；运行期不主动抛错——工具错误已被注册表归一成 ToolResult 文本。

    作用：
        把 owner_id / request_id 从状态注入 ToolContext，模型无法通过工具参数伪造身份。
    """

    async def tools_node(state: AgentState) -> dict[str, Any]:
        """执行当前工具调用并回传 tool 消息。

        参数：
            state: 当前图状态；读取 messages / owner_id / request_id。

        返回：
            状态更新：messages 追加每个工具调用对应的 ToolMessage；
            tools_used 追加本轮执行的工具名列表（由 operator.add 拼接）；
            审批被拒时 tools_used 不追加，并清空 needs_approval / approval 字段。

        异常：
            ValueError: owner_id 为空白时由 ToolContext 抛出（初始状态已校验，正常不会触发）。

        作用：
            保证 tool_calls 与 ToolMessage 一一对应，模型下一轮才能正确读取结果；
            若 state.approval 为 rejected，本轮全部调用都不执行，统一回传拒绝消息。
        """

        tool_calls = last_tool_calls(state["messages"])
        if not tool_calls:
            logger.warning("agent_tools_node_no_tool_calls")
            return {}

        context = ToolContext(owner_id=state["owner_id"], request_id=state["request_id"])

        if state.get("approval") == APPROVAL_REJECTED:
            # 审批被拒：整轮调用都不执行（含同轮只读调用），避免“半个计划”留下不一致状态
            rejected_content = rejection_tool_content(state.get("approval_reason") or "")
            rejected_messages = [
                ToolMessage(
                    content=rejected_content,
                    tool_call_id=str(tool_call.get("id") or ""),
                )
                for tool_call in tool_calls
            ]
            logger.info(
                "agent_tools_node_rejected",
                tool_names=[str(tool_call["name"]) for tool_call in tool_calls],
            )
            return {
                "messages": rejected_messages,
                "needs_approval": False,
                "approval": "",
                "approval_reason": "",
            }

        calls = [
            ToolCall(
                id=str(tool_call.get("id") or ""),
                name=str(tool_call["name"]),
                arguments_json=json.dumps(_ensure_dict(tool_call.get("args")), ensure_ascii=False),
            )
            for tool_call in tool_calls
        ]
        results = await registry.execute_calls(calls, context=context)
        tool_messages = [
            ToolMessage(content=result.content, tool_call_id=result.call_id) for result in results
        ]
        tool_names = [result.tool_name for result in results]
        logger.info("agent_tools_node_executed", tool_names=tool_names)
        return {
            "messages": tool_messages,
            "tools_used": tool_names,
            "needs_approval": False,
            "approval": "",
            "approval_reason": "",
        }

    return tools_node


def route_after_agent(state: AgentState) -> str:
    """agent 节点的条件边：终态结束，否则进入 tools 节点。

    参数：
        state: 当前图状态；读取 status。

    返回：
        END（"__end__"）表示本次运行结束；"approval" 表示先进入审批节点；
        "tools" 表示直接执行工具调用。

    异常：
        无。

    作用：
        ReAct 循环的唯一分支点：只有 agent 给出最终回答或触发步数熔断时才离开循环。
    """

    if state["status"] in {AgentStatus.COMPLETED.value, AgentStatus.MAX_STEPS.value}:
        return str(END)

    # 含 WRITE / DANGEROUS 工具调用的轮次必须先过审批节点（interrupt 等待人工决定）
    if state.get("needs_approval"):
        return "approval"

    return "tools"


def _build_openai_messages(
    messages: Sequence[AnyMessage],
    memory_context: str = "",
) -> list[ChatCompletionMessageParam]:
    """把 LangChain 消息列表转成 DeepSeekClient.chat 需要的 OpenAI 消息格式。

    参数：
        messages: 图状态里的消息序列（HumanMessage / AIMessage / ToolMessage / SystemMessage）。
        memory_context: 长期记忆渲染文本（可为空串）；非空时追加在 system prompt 末尾，
            放在固定规则之后，不破坏前缀缓存。

    返回：
        OpenAI ChatCompletionMessageParam 列表：第一条固定是 system prompt，
        其后按顺序是 user / assistant（带 tool_calls）/ tool 消息。

    异常：
        无；未知消息类型被跳过（本图不会产生其他类型）。

    作用：
        LangGraph 用 LangChain 消息做状态归约，而 3.1 的客户端只认 OpenAI 字典，
        这里是两种消息模型之间唯一的转换点；长期记忆只作为附在末尾的参考数据。
    """

    # 记忆放在固定 system 规则之后：前缀保持不变命中缓存，同时明确它是“参考数据”
    system_content = (
        f"{_AGENT_SYSTEM_PROMPT}\n\n{memory_context}"
        if memory_context.strip()
        else _AGENT_SYSTEM_PROMPT
    )
    converted: list[dict[str, Any]] = [{"role": "system", "content": system_content}]
    for message in messages:
        if isinstance(message, HumanMessage):
            converted.append({"role": "user", "content": _text_of(message)})
        elif isinstance(message, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": _text_of(message)}
            if message.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": str(tool_call.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(tool_call["name"]),
                            "arguments": json.dumps(
                                _ensure_dict(tool_call.get("args")), ensure_ascii=False
                            ),
                        },
                    }
                    for tool_call in message.tool_calls
                ]
            converted.append(item)
        elif isinstance(message, ToolMessage):
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": message.tool_call_id,
                    "content": _text_of(message),
                }
            )
        elif isinstance(message, SystemMessage):
            converted.append({"role": "system", "content": _text_of(message)})
    return cast("list[ChatCompletionMessageParam]", converted)


def _text_of(message: AnyMessage) -> str:
    """取出一条 LangChain 消息的纯文本内容。

    参数：
        message: LangChain 消息对象。

    返回：
        content 为字符串时原样返回；其他形态（多模态块列表等）返回空字符串。

    异常：
        无。

    作用：
        本图的节点只产生字符串 content；这里显式兜底，防止第三方消息结构让转换抛异常。
    """

    content = message.content
    return content if isinstance(content, str) else ""


def _parse_arguments(arguments_json: str) -> dict[str, Any]:
    """把模型给的 arguments JSON 字符串解析成 dict，供 LangChain AIMessage 存放。

    参数：
        arguments_json: 上游返回的 arguments 字符串，可能为空或不是合法 JSON。

    返回：
        解析出的字典；空字符串、非法 JSON 或不是对象时返回空字典。

    异常：
        无；解析失败不抛错，后续由工具注册表的参数校验给出可读业务错误。

    作用：
        LangChain 的 AIMessage.tool_calls 要求 args 是 dict；非法参数在这里统一降级为 {}，
        仍会走 tools 节点并拿到“缺少必填字段”的反馈，模型可据此修正。
    """

    try:
        parsed = json.loads(arguments_json or "{}")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _ensure_dict(value: Any) -> dict[str, Any]:
    """把任意值收敛成字典。

    参数：
        value: 任意值（通常是 LangChain tool_call 的 args）。

    返回：
        value 本身（当它是 dict 时）；否则空字典。

    异常：
        无。

    作用：
        在类型收窄之外提供运行时兜底，避免第三方结构变化导致序列化失败。
    """

    return value if isinstance(value, dict) else {}
