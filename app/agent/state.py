# 文件：app/agent/state.py
"""Agent 状态机共享的 State 定义、状态枚举与初始状态工厂。

职责：
    定义 LangGraph 在图节点之间传递的 AgentState（messages / 身份 / 步数 / 终态 / 工具轨迹 /
    审批与长期记忆上下文字段）；
    提供状态取值枚举 AgentStatus 与初始状态构造函数 initial_agent_state。

边界：
    不做模型调用（nodes.py）、不建图（graph.py）、不做持久化（由 checkpointer 负责）；
    不在这里放任何工具实现或提示词正文。

依赖：
    typing（TypedDict / Annotated）、operator、langchain_core.messages、
    langgraph.graph.message.add_messages。
"""

from __future__ import annotations

import operator
from enum import StrEnum
from typing import Annotated, Final, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

# 单轮最多允许的 Agent 决策步数（一次模型调用算一步）。
# 来源：总纲项目 C 验收清单“单轮最多 6 步，超限有兜底”。
AGENT_MAX_STEPS: Final[int] = 6

# 达到步数上限时的固定兜底回答模板：必须明确“未能完成”，不能编造答案。
MAX_STEPS_ANSWER_TEMPLATE: Final[str] = (
    "未能完成：已达到最大步数限制（{max_steps} 步），请缩小问题范围或补充信息后重试。"
)

# 审批决定的两种取值（写入 AgentState.approval）：审批节点写入，tools 节点消费后清空
APPROVAL_APPROVED: Final[str] = "approved"
APPROVAL_REJECTED: Final[str] = "rejected"


class AgentStatus(StrEnum):
    """一次 Agent 运行的状态取值（写入 AgentState.status，按字符串持久化）。"""

    RUNNING = "running"  # 运行中：agent 节点还未给出最终回答
    COMPLETED = "completed"  # 模型给出了无工具调用的最终回答
    MAX_STEPS = "max_steps"  # 达到最大步数，以固定“未能完成”回答结束


class AgentState(TypedDict):
    """LangGraph 状态机的共享状态。

    Attributes:
        messages: 对话与工具消息；由 add_messages 归约，节点返回新消息即追加/按 id 更新。
        owner_id: 当前用户 ID；服务端在调用前写入，模型无法修改，工具节点据此注入 ToolContext。
        request_id: 关联的请求 ID；离线脚本或测试可为 None。
        steps: 已执行的 agent 决策步数（每次 agent 节点调用加 1）。
        max_steps: 本次运行的最大步数；达到后不再执行工具，直接返回固定“未能完成”回答。
        status: 运行状态，取值见 AgentStatus（字符串存储，便于 Redis 序列化）。
        final_answer: 终态回答文本；未结束时为空字符串。
        tools_used: 本轮已执行的工具名列表；由 operator.add 拼接，便于测试与观测。
        thread_id: 带用户归属的线程 ID（user_id:thread_id）；服务端写入，用于审计与续跑。
        memory_context: 长期记忆渲染文本（可为空串）；agent 节点附在 system prompt 末尾。
        needs_approval: 本轮 tool_calls 是否含需审批工具（agent 节点写入，路由据此进审批节点）。
        approval: 审批决定："" 未决 / approved / rejected（审批节点写入，tools 节点清空）。
        approval_reason: 审批原因（脱敏后），可为空串。
    """

    messages: Annotated[list[AnyMessage], add_messages]
    owner_id: str
    request_id: str | None
    steps: int
    max_steps: int
    status: str
    final_answer: str
    tools_used: Annotated[list[str], operator.add]
    thread_id: str
    memory_context: str
    needs_approval: bool
    approval: str
    approval_reason: str


def max_steps_answer(max_steps: int) -> str:
    """生成达到步数上限时的固定兜底回答。

    参数：
        max_steps: 本次运行的最大步数，必须为正整数。

    返回：
        形如“未能完成：已达到最大步数限制（6 步），请缩小问题范围或补充信息后重试。”的文本。

    异常：
        ValueError: max_steps < 1 时抛出。

    作用：
        让“超步数”成为用户可见的明确结果，而不是空回答或异常堆栈。
    """

    if max_steps < 1:
        raise ValueError("max_steps 必须大于等于 1")
    return MAX_STEPS_ANSWER_TEMPLATE.format(max_steps=max_steps)


def initial_agent_state(
    question: str,
    *,
    owner_id: str,
    request_id: str | None = None,
    thread_id: str = "",
    memory_context: str = "",
    max_steps: int = AGENT_MAX_STEPS,
) -> AgentState:
    """构造一次图运行的初始状态。

    参数：
        question: 用户问题，去空白后不能为空。
        owner_id: 当前用户 ID，去空白后不能为空；只由服务端传入。
        request_id: 可选的请求 ID，用于把工具上下文与日志/trace 关联起来。
        thread_id: 带用户归属的线程 ID；离线单测可留空串。
        memory_context: 长期记忆渲染文本；没有长期记忆时留空串。
        max_steps: 最大决策步数，默认 AGENT_MAX_STEPS（6），必须 >= 1。

    返回：
        完整的 AgentState 字典：messages 只含一条 HumanMessage，steps=0，
        status=running，final_answer 为空串，tools_used 为空列表；
        审批字段取默认值（needs_approval=False、approval 与 approval_reason 为空串）。

    异常：
        ValueError: question 或 owner_id 去空白后为空，或 max_steps < 1 时抛出。

    作用：
        把“每次调用必须显式给出身份与步数预算”固化成唯一入口，避免调用方漏字段。
    """

    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("question 不能为空")
    cleaned_owner = owner_id.strip()
    if not cleaned_owner:
        raise ValueError("owner_id 不能为空")
    if max_steps < 1:
        raise ValueError("max_steps 必须大于等于 1")
    return {
        "messages": [HumanMessage(content=cleaned_question)],
        "owner_id": cleaned_owner,
        "request_id": request_id,
        "steps": 0,
        "max_steps": max_steps,
        "status": AgentStatus.RUNNING.value,
        "final_answer": "",
        "tools_used": [],
        "thread_id": thread_id.strip(),
        "memory_context": memory_context,
        "needs_approval": False,
        "approval": "",
        "approval_reason": "",
    }
