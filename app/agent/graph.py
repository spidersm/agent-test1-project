# 文件：app/agent/graph.py
"""构建并编译业务助手 Agent 的 LangGraph 状态图。

职责：
    把 agent / approval / tools 节点与条件边组装成 ReAct 状态机：
    START → agent →（含需审批工具）→ approval → tools → agent → … → END；
    START → agent →（纯只读工具）→ tools → agent → … → END；
    支持挂载 checkpointer（单测用 InMemorySaver，真实 Redis 8 用官方
    langgraph-checkpoint-redis 的 AsyncRedisSaver）；3.3 起写操作在 approval 节点
    通过 interrupt 暂停，等待 Command(resume=恢复值) 再继续。

边界：
    不实现节点逻辑（nodes.py / approval.py）、不定义 State（state.py）、不创建检查点存储
    （由官方 AsyncRedisSaver 或 InMemorySaver 提供）、不做 HTTP/流式路由（5.1）；
    不直接调用模型或工具（都通过注入的 registry / llm）。

依赖：
    langgraph.graph（StateGraph / START / END）、app.agent.approval / nodes / state /
    tools.registry、app.llm.client / keyring。
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agent.approval import AuditStore, make_approval_node
from app.agent.nodes import make_agent_node, make_tools_node, route_after_agent
from app.agent.state import AGENT_MAX_STEPS, AgentState
from app.agent.tools.registry import ToolRegistry
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose


def build_agent_graph(
    registry: ToolRegistry,
    llm: DeepSeekClient,
    *,
    checkpointer: Any | None = None,
    audit_store: AuditStore | None = None,
    purpose: KeyPurpose = KeyPurpose.ONLINE,
    max_steps: int = AGENT_MAX_STEPS,
    interrupt_before_tools: bool = False,
) -> Any:
    """构造并编译 Agent 状态图。

    参数：
        registry: 3.1 的工具注册表；必须至少注册一个工具，否则拒绝编译。
        llm: 模型客户端（chat 支持 tools / tool_choice）；测试可注入假实现。
        checkpointer: LangGraph 检查点存储；必传（审批的 interrupt 依赖检查点）。
            传 InMemorySaver 用于单测，传官方 AsyncRedisSaver（langgraph-checkpoint-redis）
            用于真实 Redis 8 跨进程续跑（3.3 起由 lifespan 装配）。
        audit_store: 审批审计仓库；生产路径必传（main.py 装配），单测可传 None 跳过落库。
        purpose: 模型 Key 用途；在线用 ONLINE，离线评测用 BATCH，本地脚本用 DEV。
        max_steps: 单轮最大决策步数，默认 AGENT_MAX_STEPS（6），必须 >= 1。
        interrupt_before_tools: True 时在 tools 节点执行前静态中断（图停住、检查点已保存），
            用于验证“同 thread_id 中断后能续跑”；3.3 会用动态 interrupt 取代它做审批。

    返回：
        编译后的图对象（CompiledStateGraph）。返回值类型保持 Any：
        LangGraph 1.x 的泛型参数随小版本变化，避免把类型签名绑死在第三方泛型上。
        调用方用 ainvoke(state, config) 运行、aget_state(config) 查看状态与 next 节点。

    异常：
        ValueError: max_steps < 1、registry 里没有任何工具，或 checkpointer 为 None 时抛出
            （配置错误在启动期暴露，不要等到第一次写操作才发现无法中断恢复）。

    作用：
        图结构：agent 决定“直接回答 / 调工具 / 超步数兜底”；含需审批工具先经 approval
        节点（interrupt 暂停、恢复后写审计），再由 tools 执行；tools 固定回到 agent。
    """

    if max_steps < 1:
        raise ValueError("max_steps 必须大于等于 1")
    if not registry.tool_names():
        raise ValueError("工具注册表为空：至少注册一个工具再编译 Agent 图")
    if checkpointer is None:
        # 审批节点依赖 interrupt()，没有 checkpointer 就无法持久化中断点、也无法恢复
        raise ValueError(
            "Agent 图包含审批中断，必须提供 checkpointer（InMemorySaver 或 AsyncRedisSaver）"
        )

    # StateGraph 的泛型签名随 LangGraph 1.x 小版本变化，builder 用 Any 避免类型检查被版本绑死
    builder: Any = StateGraph(AgentState)
    builder.add_node("agent", make_agent_node(registry, llm, purpose=purpose))
    builder.add_node("approval", make_approval_node(registry, audit_store))
    builder.add_node("tools", make_tools_node(registry))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"approval": "approval", "tools": "tools", END: END},
    )
    builder.add_edge("approval", "tools")
    builder.add_edge("tools", "agent")
    compile_kwargs: dict[str, Any] = {"checkpointer": checkpointer}
    if interrupt_before_tools:
        compile_kwargs["interrupt_before"] = ["tools"]
    return builder.compile(**compile_kwargs)


def build_thread_config(thread_id: str) -> dict[str, Any]:
    """构造带 thread_id 的 LangGraph 运行配置。

    参数：
        thread_id: 线程 ID，去空白后不能为空；同一线程共享同一份检查点历史。

    返回：
        {"configurable": {"thread_id": thread_id}}，可直接作为 ainvoke 的 config。

    异常：
        ValueError: thread_id 去空白后为空时抛出。

    作用：
        统一配置形状，避免调用方写错 configurable 层级导致检查点读不到。
    """

    cleaned = thread_id.strip()
    if not cleaned:
        raise ValueError("thread_id 不能为空")
    return {"configurable": {"thread_id": cleaned}}
