# 文件：app/api/routes/agent.py
"""Agent 运行、人工审批、审计与长期记忆的 HTTP 接口。

职责：
    POST /v1/agent/runs                    发起一次Agent运行；写操作会在审批节点暂停并返回待审批载荷
    GET  /v1/agent/runs/{thread_id}           查询某个线程当前状态（等待审批 / 已完成 / 超步数）
    POST /v1/agent/runs/{thread_id}/approval  提交审批决定（批准/拒绝）并从断点续跑
    GET  /v1/agent/audit                      查询当前用户的审批审计（谁、何时、批准了什么脱敏参数）
    PUT/GET/DELETE /v1/agent/memories         长期偏好的写入、列表、删除与语义召回

边界：
    不实现图节点与审批逻辑（app.agent.graph / approval / memory 负责）；
    不信任客户端传入的用户身份：user_id 只来自 JWT，thread_id 由服务端拼上 user_id 前缀；
    不返回工具参数原文（审批载荷里只有脱敏副本）。

依赖：
    FastAPI、langgraph.types.Command、app.api.deps、app.agent.graph / memory / approval / state、
    app.core.errors、app.core.logging。
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Path, Query, Request
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent.approval import AuditEntry, AuditStore
from app.agent.graph import build_thread_config
from app.agent.memory import (
    AGENT_ID_PART_RE,
    MEMORY_CONTENT_MAX_CHARS,
    MEMORY_KEY_RE,
    MemoryHit,
    MemoryItem,
    UserMemoryService,
    build_agent_thread_id,
    render_memory_context,
)
from app.agent.state import initial_agent_state
from app.api.deps import get_current_user
from app.core.config import Settings
from app.core.errors import (
    AppError,
    ConflictError,
    InvalidArgumentError,
    NotFoundError,
    ServiceDegradedError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/agent", tags=["agent"])

# 审批载荷顶层的类型标识：前端按它区分“审批”与其他事件（5.1 统一事件协议时沿用）
_APPROVAL_REQUIRED_TYPE = "approval_required"
# 可以视为终态的 Agent 状态：只有终态才对外暴露 final_answer
_TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "max_steps"})


class AgentRunIn(BaseModel):
    """发起 Agent 运行的请求体。

    Attributes:
        thread_id: 客户端线程 ID；服务端会拼上当前用户 ID 作为真正的 LangGraph thread_id。
        message: 用户消息；去空白后不能为空。
    """

    model_config = ConfigDict(extra="forbid")

    thread_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=AGENT_ID_PART_RE.pattern,
        description="客户端线程 ID，只含字母/数字/下划线/短横线",
    )
    message: str = Field(min_length=1, max_length=2000, description="用户消息")

    @field_validator("message")
    @classmethod
    def _message_not_blank(cls, value: str) -> str:
        """拒绝纯空白消息并返回去空白后的文本。

        参数：
            value: 客户端原始消息。

        返回：
            去掉首尾空白的消息。

        异常：
            ValueError: 去空白后为空时抛出（全局处理器转 400 INVALID_ARGUMENT）。

        作用：
            避免把空白问题送进模型白白消耗 token。
        """

        cleaned = value.strip()
        if not cleaned:
            raise ValueError("message 不能为空白")
        return cleaned


class ApprovalDecisionIn(BaseModel):
    """提交审批决定的请求体。

    Attributes:
        approved: True 批准、False 拒绝。
        reason: 可选原因；去空白后为空归一为 None。
    """

    model_config = ConfigDict(extra="forbid")

    approved: bool = Field(description="是否批准本轮待审批的工具调用")
    reason: str | None = Field(default=None, max_length=200, description="审批原因（可选）")

    @field_validator("reason")
    @classmethod
    def _reason_normalized(cls, value: str | None) -> str | None:
        """原因去空白，空串归一为 None。

        参数：
            value: 客户端传入的原因或 None。

        返回：
            去空白后的原因；空串返回 None。

        异常：
            无。

        作用：
            避免把空原因写进审计行。
        """

        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class ApprovalCallOut(BaseModel):
    """一条待审批工具调用的对外视图（参数已脱敏）。

    Attributes:
        call_id: 模型给这次调用分配的 ID。
        tool_name: 工具名。
        tool_tier: 工具分级（write / dangerous）。
        arguments: 脱敏后的参数。
    """

    call_id: str
    tool_name: str
    tool_tier: str
    arguments: dict[str, Any]


class PendingApprovalOut(BaseModel):
    """等待人工审批的载荷。

    Attributes:
        type: 固定为 approval_required。
        calls: 需要审批的工具调用列表。
    """

    type: str = _APPROVAL_REQUIRED_TYPE
    calls: list[ApprovalCallOut]


class AgentRunOut(BaseModel):
    """一次 Agent 运行的状态响应。

    Attributes:
        thread_id: 客户端传入的线程 ID（回显，不含用户前缀）。
        status: awaiting_approval / completed / max_steps / running。
        steps: 已执行的模型决策步数。
        final_answer: 终态回答；非终态为 None。
        tools_used: 已实际执行的工具名列表。
        pending_approval: 等待审批时的载荷；其他状态为 None。
    """

    thread_id: str
    status: str
    steps: int
    final_answer: str | None
    tools_used: list[str]
    pending_approval: PendingApprovalOut | None


class AuditItemOut(BaseModel):
    """一条审批审计的对外视图。

    Attributes:
        id: 审计行主键。
        thread_id: 带用户归属的线程 ID（user_id:thread_id）。
        call_id: 工具调用 ID。
        tool_name: 工具名。
        tool_tier: 工具分级。
        arguments: 脱敏后的参数。
        decision: approved / rejected。
        reason: 审批原因；可为 None。
        decided_at: 审批决定时刻（UTC）。
    """

    id: int
    thread_id: str
    call_id: str
    tool_name: str
    tool_tier: str
    arguments: dict[str, Any]
    decision: str
    reason: str | None
    decided_at: datetime


class AuditListOut(BaseModel):
    """审计列表响应。

    Attributes:
        items: 按决定时刻倒序的审计记录。
    """

    items: list[AuditItemOut]


class MemoryPutIn(BaseModel):
    """写入长期偏好的请求体。

    Attributes:
        content: 偏好正文；去空白后不能为空。
    """

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=MEMORY_CONTENT_MAX_CHARS, description="偏好正文")

    @field_validator("content")
    @classmethod
    def _content_not_blank(cls, value: str) -> str:
        """拒绝纯空白偏好并返回去空白后的文本。

        参数：
            value: 客户端原始正文。

        返回：
            去掉首尾空白的正文。

        异常：
            ValueError: 去空白后为空时抛出。

        作用：
            空白偏好没有意义，提前在参数层拒绝。
        """

        cleaned = value.strip()
        if not cleaned:
            raise ValueError("content 不能为空白")
        return cleaned


class MemoryItemOut(BaseModel):
    """一条长期偏好的对外视图。

    Attributes:
        memory_key: 偏好键。
        content: 偏好正文。
        source_thread_id: 写入这条偏好的线程 ID；可为 None。
        updated_at: 最近一次覆盖时刻（UTC）。
    """

    memory_key: str
    content: str
    source_thread_id: str | None
    updated_at: datetime


class MemoryListOut(BaseModel):
    """长期偏好列表响应。

    Attributes:
        items: 按最近更新倒序的偏好。
    """

    items: list[MemoryItemOut]


class MemoryRecallItemOut(BaseModel):
    """一条语义召回结果。

    Attributes:
        memory_key: 偏好键。
        content: 偏好正文。
        score: 余弦相似度分数。
    """

    memory_key: str
    content: str
    score: float


class MemoryRecallOut(BaseModel):
    """语义召回响应。

    Attributes:
        query: 实际用于召回的查询文本。
        items: 按相似度倒序的命中。
    """

    query: str
    items: list[MemoryRecallItemOut]


class MemoryDeleteOut(BaseModel):
    """删除长期偏好的响应。

    Attributes:
        memory_key: 被删除的偏好键。
        deleted: 是否确实删除了一行（原本不存在为 False）。
    """

    memory_key: str
    deleted: bool


def _get_agent_graph(request: Request) -> Any:
    """取出应用级 Agent 图。

    参数：
        request: 当前请求；从 request.app.state.agent_graph 取。

    返回：
        编译后的 LangGraph 图（或测试注入的假实现）。

    异常：
        ServiceDegradedError: 生命周期未装配 Agent 图（如 TEST 环境或启动失败）。

    作用：
        与 app.api.deps 的依赖同模式，但只被本路由使用，先放在路由模块内。
    """

    graph = getattr(request.app.state, "agent_graph", None)
    if graph is None:
        raise ServiceDegradedError("Agent 图未初始化")
    return graph


def _get_audit_store(request: Request) -> AuditStore:
    """取出应用级审计仓库。

    参数：
        request: 当前请求；从 request.app.state.agent_audit 取。

    返回：
        AuditStore 实例。

    异常：
        ServiceDegradedError: 生命周期未装配审计仓库时抛出。
    """

    store = getattr(request.app.state, "agent_audit", None)
    if store is None:
        raise ServiceDegradedError("审计仓库未初始化")
    return cast(AuditStore, store)


def _get_memory_service(request: Request) -> UserMemoryService:
    """取出应用级长期记忆服务。

    参数：
        request: 当前请求；从 request.app.state.agent_memory 取。

    返回：
        UserMemoryService 实例。

    异常：
        ServiceDegradedError: 生命周期未装配长期记忆服务时抛出。
    """

    service = getattr(request.app.state, "agent_memory", None)
    if service is None:
        raise ServiceDegradedError("长期记忆未初始化")
    return cast(UserMemoryService, service)


def _pending_interrupts(snapshot: Any) -> tuple[Any, ...]:
    """取出 StateSnapshot 上的待处理中断。

    参数：
        snapshot: LangGraph aget_state 的返回值（或测试用的假快照）。

    返回：
        Interrupt 元组；没有中断时为空元组。

    异常：
        无。

    作用：
        LangGraph 1.x 的 StateSnapshot 自带 interrupts 属性；这里仍回退读取 tasks，
        避免小版本差异导致“明明在等审批却判成没有中断”。
    """

    interrupts = getattr(snapshot, "interrupts", None)
    if interrupts:
        return tuple(interrupts)
    collected: list[Any] = []
    for task in getattr(snapshot, "tasks", ()) or ():
        collected.extend(getattr(task, "interrupts", ()) or ())
    return tuple(collected)


def _build_run_out(thread_id: str, snapshot: Any) -> AgentRunOut:
    """把 LangGraph 的 StateSnapshot 映射成对外响应。

    参数：
        thread_id: 客户端线程 ID（回显用）。
        snapshot: aget_state 的返回值。

    返回：
        AgentRunOut；等待审批时 status=awaiting_approval 且带 pending_approval。

    异常：
        无；字段缺失时用安全默认值，不会把内部异常结构暴露给客户端。

    作用：
        路由层唯一的“状态 → 响应”转换点，保证三个运行相关接口的响应结构完全一致。
    """

    values = dict(getattr(snapshot, "values", None) or {})
    interrupts = _pending_interrupts(snapshot)
    pending: PendingApprovalOut | None = None
    if interrupts:
        payload = getattr(interrupts[0], "value", None)
        raw_calls = payload.get("calls") if isinstance(payload, Mapping) else None
        calls = [
            ApprovalCallOut.model_validate(item)
            for item in (raw_calls or [])
            if isinstance(item, Mapping)
        ]
        pending = PendingApprovalOut(calls=calls)

    status = "awaiting_approval" if pending is not None else str(values.get("status") or "running")
    raw_answer = values.get("final_answer")
    final_answer = str(raw_answer) if raw_answer and status in _TERMINAL_STATUSES else None
    return AgentRunOut(
        thread_id=thread_id,
        status=status,
        steps=int(values.get("steps") or 0),
        final_answer=final_answer,
        tools_used=[str(name) for name in (values.get("tools_used") or [])],
        pending_approval=pending,
    )


async def _aget_state_or_degrade(graph: Any, config: dict[str, Any]) -> Any:
    """读取线程状态；非预期异常统一转 503。

    参数：
        graph: Agent 图（或假实现）。
        config: build_thread_config 构造的运行配置。

    返回：
        aget_state 的返回值。

    异常：
        AppError: 原样上抛（保留统一错误结构）。
        ServiceDegradedError: 其他异常统一转 503，不把内部堆栈暴露给用户。

    作用：
        读取状态失败（Redis 连接错误等）按服务降级处理，与写路径口径一致。
    """

    try:
        return await graph.aget_state(config)
    except AppError:
        raise
    except Exception as exc:
        logger.exception(
            "agent_state_read_failed",
            thread_id=config.get("configurable", {}).get("thread_id", "-"),
        )
        raise ServiceDegradedError("助手暂时不可用，请稍后重试") from exc


# @router.post：注册 POST /v1/agent/runs；依赖 get_current_user，未认证不会执行本函数
@router.post("/runs", response_model=AgentRunOut, summary="发起一次 Agent 运行")
async def create_agent_run(
    request: Request,
    payload: AgentRunIn,
    user_id: Annotated[str, Depends(get_current_user)],
) -> AgentRunOut:
    """发起一次 Agent 运行；遇到写操作会停在审批中断并返回待审批载荷。

    参数：
        request: 当前请求；提供 settings、agent_graph、agent_memory 与 request_id。
        payload: thread_id 与用户消息。
        user_id: JWT sub；线程 ID 与工具上下文都以它为准。

    返回：
        AgentRunOut：awaiting_approval（带 pending_approval）、completed 或 max_steps。

    异常：
        ConflictError: 该线程还有未处理的审批中断，不能重复发起。
        ServiceDegradedError: Agent 图未初始化或执行期发生非预期异常。
        AppError: 模型调用等可预期错误原样上抛（由全局处理器转统一结构）。

    副作用：
        写一条或几条 LangGraph 检查点；若停在审批，前端需再调用审批接口续跑；
        长期记忆召回在请求内完成（失败降级为不使用记忆）。
    """

    graph = _get_agent_graph(request)
    settings: Settings = request.app.state.settings
    request_id = getattr(request.state, "request_id", "-")
    full_thread_id = build_agent_thread_id(user_id, payload.thread_id)
    config = build_thread_config(full_thread_id)

    snapshot = await _aget_state_or_degrade(graph, config)
    # 同一线程只有在“没有待处理中断”时才能发起新运行，否则会覆盖等待审批的上下文
    if _pending_interrupts(snapshot) or (snapshot.next and snapshot.values):
        raise ConflictError("该线程正在等待审批或尚未结束，请先处理已有运行")

    memory: UserMemoryService | None = getattr(request.app.state, "agent_memory", None)
    memory_context = ""
    if memory is not None:
        try:
            hits = await memory.recall(owner_id=user_id, query=payload.message)
            memory_context = render_memory_context(hits)
        except Exception:
            # 长期记忆不是主链路：召回失败降级为不使用记忆，不能阻断对话
            logger.warning("agent_memory_recall_failed", exc_info=True)

    state = initial_agent_state(
        payload.message,
        owner_id=user_id,
        request_id=request_id,
        thread_id=full_thread_id,
        max_steps=settings.agent_max_steps,
        memory_context=memory_context,
    )
    try:
        await graph.ainvoke(state, config=config)
        snapshot = await graph.aget_state(config)
    except AppError:
        raise
    except Exception as exc:
        logger.exception("agent_run_failed", thread_id=full_thread_id)
        raise ServiceDegradedError("助手暂时不可用，请稍后重试") from exc
    return _build_run_out(payload.thread_id, snapshot)


# @router.get：注册 GET /v1/agent/runs/{thread_id}；依赖 get_current_user
@router.get("/runs/{thread_id}", response_model=AgentRunOut, summary="查询线程当前状态")
async def read_agent_run(
    request: Request,
    thread_id: Annotated[str, Path(min_length=1, max_length=64, pattern=AGENT_ID_PART_RE.pattern)],
    user_id: Annotated[str, Depends(get_current_user)],
) -> AgentRunOut:
    """查询某个线程当前的状态与待审批载荷。

    参数：
        request: 当前请求；提供 agent_graph。
        thread_id: 客户端线程 ID；服务端拼上 user_id 前缀后再查。
        user_id: JWT sub。

    返回：
        AgentRunOut：线程不存在时抛 404，不会返回其他用户线程的信息。

    异常：
        NotFoundError: 该用户下没有这个线程（从未发起或已清理）。
        ServiceDegradedError: Agent 图未初始化或读取失败。

    副作用：
        只读一次检查点。
    """

    graph = _get_agent_graph(request)
    full_thread_id = build_agent_thread_id(user_id, thread_id)
    config = build_thread_config(full_thread_id)
    snapshot = await _aget_state_or_degrade(graph, config)
    if not getattr(snapshot, "values", None):
        raise NotFoundError("线程不存在或尚未发起运行")
    return _build_run_out(thread_id, snapshot)


# @router.post：注册 POST /v1/agent/runs/{thread_id}/approval；依赖 get_current_user
@router.post(
    "/runs/{thread_id}/approval",
    response_model=AgentRunOut,
    summary="提交审批决定并从断点续跑",
)
async def submit_agent_approval(
    request: Request,
    thread_id: Annotated[str, Path(min_length=1, max_length=64, pattern=AGENT_ID_PART_RE.pattern)],
    payload: ApprovalDecisionIn,
    user_id: Annotated[str, Depends(get_current_user)],
) -> AgentRunOut:
    """提交人工审批决定，并用 Command(resume=恢复值) 从断点续跑。

    参数：
        request: 当前请求；提供 agent_graph。
        thread_id: 客户端线程 ID；服务端拼上 user_id 前缀后再查。
        payload: approved 与可选 reason。
        user_id: JWT sub；只有本人线程能提交审批。

    返回：
        AgentRunOut：续跑后的状态（可能又停在下一轮审批，或 completed / max_steps）。

    异常：
        NotFoundError: 该用户下没有这个线程。
        ConflictError: 线程当前不在等待审批（没有待处理中断）。
        ServiceDegradedError: Agent 图未初始化或续跑时发生非预期异常。
        AppError: 模型调用等可预期错误原样上抛。

    副作用：
        恢复图执行并写入新的检查点；审批节点把决定写入 agent_audit_log；
        批准时工具真正执行（如 todo_create 写待办）。
    """

    graph = _get_agent_graph(request)
    full_thread_id = build_agent_thread_id(user_id, thread_id)
    config = build_thread_config(full_thread_id)
    snapshot = await _aget_state_or_degrade(graph, config)
    if not getattr(snapshot, "values", None):
        raise NotFoundError("线程不存在或尚未发起运行")
    if not _pending_interrupts(snapshot):
        raise ConflictError("该运行当前不在等待审批的状态")

    resume_value = {"approved": payload.approved, "reason": payload.reason or ""}
    try:
        # Command(resume=恢复值) 是 LangGraph 动态中断的恢复入口：图从审批节点重新执行
        await graph.ainvoke(Command(resume=resume_value), config=config)
        snapshot = await graph.aget_state(config)
    except AppError:
        raise
    except Exception as exc:
        logger.exception("agent_approval_resume_failed", thread_id=full_thread_id)
        raise ServiceDegradedError("助手暂时不可用，请稍后重试") from exc
    return _build_run_out(thread_id, snapshot)


# @router.get：注册 GET /v1/agent/audit；依赖 get_current_user
@router.get("/audit", response_model=AuditListOut, summary="查询本人审批审计记录")
async def list_agent_audit(
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
    thread_id: Annotated[
        str | None,
        Query(min_length=1, max_length=64, pattern=AGENT_ID_PART_RE.pattern),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> AuditListOut:
    """查询当前用户的审批审计记录。

    参数：
        request: 当前请求；提供 agent_audit。
        user_id: JWT sub；只查这个用户的记录。
        thread_id: 可选，只查某个客户端线程（服务端会拼上 user_id 前缀）。
        limit: 最多返回条数，1–200，默认 50。

    返回：
        AuditListOut：按决定时刻倒序的审计记录。

    异常：
        ServiceDegradedError: 审计仓库未初始化时抛出。

    副作用：
        只读一次数据库。
    """

    store = _get_audit_store(request)
    full_thread_id = build_agent_thread_id(user_id, thread_id) if thread_id is not None else None
    entries = await store.list_for_user(user_id, thread_id=full_thread_id, limit=limit)
    return AuditListOut(items=[_audit_to_out(entry) for entry in entries])


def _audit_to_out(entry: AuditEntry) -> AuditItemOut:
    """把审计仓库的 AuditEntry 转成响应模型。

    参数：
        entry: AuditStore 查出的审计条目。

    返回：
        AuditItemOut。

    异常：
        无。

    作用：
        路由层唯一的审计结构转换点。
    """

    return AuditItemOut(
        id=entry.id,
        thread_id=entry.thread_id,
        call_id=entry.call_id,
        tool_name=entry.tool_name,
        tool_tier=entry.tool_tier,
        arguments=entry.arguments,
        decision=entry.decision,
        reason=entry.reason,
        decided_at=entry.decided_at,
    )


def _memory_to_out(item: MemoryItem) -> MemoryItemOut:
    """把长期记忆条目转成响应模型。

    参数：
        item: UserMemoryService 返回的 MemoryItem。

    返回：
        MemoryItemOut。

    异常：
        无。

    作用：
        路由层唯一的记忆结构转换点。
    """

    return MemoryItemOut(
        memory_key=item.memory_key,
        content=item.content,
        source_thread_id=item.source_thread_id,
        updated_at=item.updated_at,
    )


# @router.put：注册 PUT /v1/agent/memories/{memory_key}；依赖 get_current_user
@router.put(
    "/memories/{memory_key}", response_model=MemoryItemOut, summary="写入或覆盖一条长期偏好"
)
async def put_agent_memory(
    request: Request,
    memory_key: Annotated[str, Path(min_length=1, max_length=64, pattern=MEMORY_KEY_RE.pattern)],
    payload: MemoryPutIn,
    user_id: Annotated[str, Depends(get_current_user)],
) -> MemoryItemOut:
    """写入或覆盖当前用户的一条长期偏好。

    参数：
        request: 当前请求；提供 agent_memory。
        memory_key: 偏好键（如 reply_style）。
        payload: 偏好正文。
        user_id: JWT sub；偏好归属当前用户。

    返回：
        MemoryItemOut：写入后的偏好。

    异常：
        InvalidArgumentError: 记忆参数校验失败（来自服务层 ValueError）。
        ServiceDegradedError: 长期记忆未初始化或编码 / 存储失败。

    副作用：
        写一次 MySQL 并 upsert 一个 Qdrant 向量点。
    """

    memory = _get_memory_service(request)
    try:
        item = await memory.remember(
            owner_id=user_id,
            memory_key=memory_key,
            content=payload.content,
        )
    except ValueError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    except Exception as exc:
        logger.exception("agent_memory_write_failed", memory_key=memory_key)
        raise ServiceDegradedError("长期记忆暂不可用，请稍后重试") from exc
    return _memory_to_out(item)


# @router.get：注册 GET /v1/agent/memories；依赖 get_current_user
@router.get("/memories", response_model=MemoryListOut, summary="列出本人长期偏好")
async def list_agent_memories(
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
) -> MemoryListOut:
    """列出当前用户的全部长期偏好。

    参数：
        request: 当前请求；提供 agent_memory。
        user_id: JWT sub。

    返回：
        MemoryListOut：按最近更新倒序的偏好。

    异常：
        ServiceDegradedError: 长期记忆未初始化或读取失败。

    副作用：
        只读一次 MySQL。
    """

    memory = _get_memory_service(request)
    try:
        items = await memory.list_memories(user_id)
    except Exception as exc:
        logger.exception("agent_memory_list_failed")
        raise ServiceDegradedError("长期记忆暂不可用，请稍后重试") from exc
    return MemoryListOut(items=[_memory_to_out(item) for item in items])


# @router.get：注册 GET /v1/agent/memories/recall；依赖 get_current_user
# 该路径必须定义在 /memories/{memory_key} 的同方法路由之前，避免 recall 被当成偏好键
@router.get("/memories/recall", response_model=MemoryRecallOut, summary="语义召回本人长期偏好")
async def recall_agent_memories(
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
    query: Annotated[str, Query(min_length=1, max_length=500)],
    top_k: Annotated[int | None, Query(ge=1, le=10)] = None,
) -> MemoryRecallOut:
    """按语义相似度召回当前用户的长期偏好。

    参数：
        request: 当前请求；提供 agent_memory。
        user_id: JWT sub；召回只限本人偏好。
        query: 查询文本。
        top_k: 可选召回条数，1–10；不传用服务默认值。

    返回：
        MemoryRecallOut：query 与按相似度倒序的命中列表。

    异常：
        InvalidArgumentError: 查询参数校验失败（来自服务层 ValueError）。
        ServiceDegradedError: 长期记忆未初始化或编码 / 检索失败。

    副作用：
        读一次 Qdrant；不写任何存储。
    """

    memory = _get_memory_service(request)
    try:
        hits: list[MemoryHit] = await memory.recall(owner_id=user_id, query=query, top_k=top_k)
    except ValueError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    except Exception as exc:
        logger.exception("agent_memory_recall_request_failed")
        raise ServiceDegradedError("长期记忆暂不可用，请稍后重试") from exc
    return MemoryRecallOut(
        query=query.strip(),
        items=[
            MemoryRecallItemOut(memory_key=hit.memory_key, content=hit.content, score=hit.score)
            for hit in hits
        ],
    )


# @router.delete：注册 DELETE /v1/agent/memories/{memory_key}；依赖 get_current_user
@router.delete("/memories/{memory_key}", response_model=MemoryDeleteOut, summary="删除一条长期偏好")
async def delete_agent_memory(
    request: Request,
    memory_key: Annotated[str, Path(min_length=1, max_length=64, pattern=MEMORY_KEY_RE.pattern)],
    user_id: Annotated[str, Depends(get_current_user)],
) -> MemoryDeleteOut:
    """删除当前用户的一条长期偏好。

    参数：
        request: 当前请求；提供 agent_memory。
        memory_key: 偏好键。
        user_id: JWT sub。

    返回：
        MemoryDeleteOut：deleted 表示原本是否存在并被删除。

    异常：
        ServiceDegradedError: 长期记忆未初始化或删除失败。

    副作用：
        删一行 MySQL 并删除对应的 Qdrant 向量点。
    """

    memory = _get_memory_service(request)
    try:
        deleted = await memory.forget(user_id, memory_key)
    except ValueError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    except Exception as exc:
        logger.exception("agent_memory_delete_failed", memory_key=memory_key)
        raise ServiceDegradedError("长期记忆暂不可用，请稍后重试") from exc
    return MemoryDeleteOut(memory_key=memory_key, deleted=deleted)
