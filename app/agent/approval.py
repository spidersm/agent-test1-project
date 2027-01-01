# 文件：app/agent/approval.py
"""高危工具的人工审批：参数脱敏、审批节点（interrupt / resume）与审批审计仓库。

职责：
    1) mask_arguments / mask_text：对工具参数里的敏感键与手机号/邮箱脱敏，
       审批展示与审计入库都只用脱敏副本；参数原文留在图状态里，供批准后的 tools 节点执行；
    2) requires_approval：按 3.1 注册表的 ToolTier 判断是否必须人工审批（WRITE / DANGEROUS）；
    3) make_approval_node：LangGraph 审批节点，调用 interrupt(payload) 暂停等待人工决定，
       恢复后解析决定（格式不合法按拒绝处理，fail-closed）并写审计；
    4) AuditStore：agent_audit_log 的写入与按用户 / 线程查询。

边界：
    不执行工具（nodes.py 的 tools 节点负责）；不改注册表与工具分级（3.1 负责）；
    不做审批 UI 与消息推送；不保存未脱敏的参数原文。

依赖：
    langchain_core.messages、langgraph.types.interrupt、SQLAlchemy、
    app.agent.state / app.agent.tools.registry、app.models.audit、app.core.logging。
"""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.types import interrupt
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.agent.state import APPROVAL_APPROVED, APPROVAL_REJECTED, AgentState
from app.agent.tools.registry import ToolRegistry, ToolTier
from app.core.logging import get_logger
from app.models.audit import AgentAuditLog
from app.models.base import utc_now

logger = get_logger(__name__)

# 需要人工审批的分级：写操作与高危操作；只读工具直接执行
APPROVAL_REQUIRED_TIERS: Final[frozenset[ToolTier]] = frozenset(
    {ToolTier.WRITE, ToolTier.DANGEROUS}
)
# 审批原因的最大长度：与 agent_audit_log.reason 列宽（200）一致
APPROVAL_REASON_MAX_CHARS: Final[int] = 200
# 单个字符串参数保留的最大字符数：超长截断，避免把大段文本写进审批展示与审计
_MASKED_TEXT_MAX_CHARS: Final[int] = 120
# 递归脱敏的最大深度：防止模型构造极深嵌套把序列化打爆
_MASK_MAX_DEPTH: Final[int] = 4
# 审计里 arguments_masked 字段（JSON 文本）的长度上限：脱敏后仍超长时硬截断
_AUDIT_ARGS_MAX_CHARS: Final[int] = 4000
# 敏感参数值的占位符：不保留任何原字符
_MASKED: Final[str] = "***"
# 敏感键名：包含这些词（不区分大小写）的参数值整体替换为 ***
_SENSITIVE_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(password|passwd|secret|token|api[_-]?key|authorization|cookie|credential)",
    re.IGNORECASE,
)
# 中国大陆手机号：保留前 3 位与后 4 位，中间 4 位打码（138****5678）
_PHONE_RE: Final[re.Pattern[str]] = re.compile(r"(?<!\d)(1[3-9]\d)\d{4}(\d{4})(?!\d)")
# 邮箱：只保留用户名首字符与域名（a***@example.com）
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"([A-Za-z0-9])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})"
)


def mask_text(value: str) -> str:
    """对单个字符串做手机号、邮箱脱敏并按上限截断。

    参数：
        value: 原始字符串（参数值、审批原因等）。

    返回：
        脱敏并截断后的字符串；超长时追加“截断，原长 N”说明。

    异常：
        无。

    作用：
        任何要进入审批展示、日志或审计表的自由文本都先过这里，避免 PII 原样落库。
    """

    masked = _PHONE_RE.sub(r"\1****\2", value)
    masked = _EMAIL_RE.sub(r"\1***@\2", masked)
    if len(masked) > _MASKED_TEXT_MAX_CHARS:
        # 截断说明保留原长，便于排障时判断是否被截断过；截断按脱敏后的长度计
        masked = f"{masked[:_MASKED_TEXT_MAX_CHARS]}…(截断，原长 {len(value)})"
    return masked


def _mask_value(value: Any, depth: int) -> Any:
    """递归脱敏任意 JSON 值（内部辅助）。

    参数：
        value: 待脱敏的值；dict / list / str / 标量之一。
        depth: 剩余递归深度；<= 0 时不再展开。

    返回：
        脱敏副本：敏感键的值替换为 ***，字符串脱敏，标量原样，过深结构标记截断。

    异常：
        无。

    作用：
        参数可能是任意嵌套 JSON；限制深度与逐层脱敏保证输出一定可序列化且不泄露 PII。
    """

    if depth <= 0:
        return f"[嵌套过深，已截断:{type(value).__name__}]"
    if isinstance(value, Mapping):
        return {
            str(key): (
                _MASKED if _SENSITIVE_KEY_RE.search(str(key)) else _mask_value(item, depth - 1)
            )
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_mask_value(item, depth - 1) for item in value]
    if isinstance(value, str):
        return mask_text(value)
    if value is None or isinstance(value, bool | int | float):
        return value
    return mask_text(str(value))


def mask_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """对一次工具调用的参数做脱敏，返回可安全展示与入库的副本。

    参数：
        arguments: 工具参数（模型给的 JSON 对象解析后的 dict）。

    返回：
        脱敏后的 dict：敏感键整值替换为 ***，手机号/邮箱打码，长字符串截断。

    异常：
        无。

    作用：
        审批展示（给用户看“要执行什么”）与审计落库统一使用这份副本。
    """

    return {
        str(key): (
            _MASKED if _SENSITIVE_KEY_RE.search(str(key)) else _mask_value(value, _MASK_MAX_DEPTH)
        )
        for key, value in arguments.items()
    }


def requires_approval(registry: ToolRegistry, tool_name: str) -> bool:
    """判断一个工具调用是否需要人工审批。

    参数：
        registry: 3.1 的工具注册表。
        tool_name: 模型要调用的工具名。

    返回：
        工具分级属于 WRITE / DANGEROUS 返回 True；只读工具或未注册工具返回 False。

    异常：
        无；未注册工具不抛错——交给 tools 节点由注册表回 business_error，不需要审批。

    作用：
        审批分级的唯一判定入口，agent 节点（标记 needs_approval）与审批节点共用。
    """

    try:
        spec = registry.get_spec(tool_name)
    except KeyError:
        return False
    return spec.tier in APPROVAL_REQUIRED_TIERS


def parse_approval_decision(raw: Any) -> tuple[bool, str]:
    """解析人工审批的恢复值，格式不合法时按拒绝处理（fail-closed）。

    参数：
        raw: Command(resume=恢复值) 传回的值；约定为 {"approved": bool, "reason": str}，
            也兼容直接传 bool。

    返回：
        (是否批准, 脱敏并限长后的原因)；原因为空时返回空字符串。

    异常：
        无。

    作用：
        审批是安全闸门：任何解析失败都必须落到“拒绝”，不能因为格式怪就放行。
    """

    if isinstance(raw, bool):
        return raw, ""
    if isinstance(raw, Mapping) and isinstance(raw.get("approved"), bool):
        raw_reason = raw.get("reason")
        reason = mask_text(raw_reason.strip()) if isinstance(raw_reason, str) else ""
        return bool(raw["approved"]), reason[:APPROVAL_REASON_MAX_CHARS]
    logger.warning("approval_decision_invalid", value_type=type(raw).__name__)
    return False, ""


def rejection_tool_content(reason: str) -> str:
    """构造“用户拒绝”时回传给模型的 ToolMessage 文本。

    参数：
        reason: 审批人填写的原因（已脱敏）；可为空字符串。

    返回：
        JSON 文本：{"ok": false, "error_type": "business_error", "message", "hint"}，
        结构与 3.1 注册表的错误结果一致，模型能按同一套规则理解。

    异常：
        无。

    作用：
        拒绝不是系统错误，而是可向用户解释的业务结果；错误信息写给模型看，引导它停止重试。
    """

    message = "用户拒绝了本次操作，本轮工具调用均未执行。"
    if reason:
        message = f"{message}原因：{reason}"
    return json.dumps(
        {
            "ok": False,
            "error_type": "business_error",
            "message": message,
            "hint": "不要重复发起同一操作；请向用户说明未执行及原因。",
        },
        ensure_ascii=False,
    )


def last_tool_calls(messages: list[AnyMessage] | tuple[AnyMessage, ...]) -> list[dict[str, Any]]:
    """取出消息序列中最后一条 AIMessage 的 tool_calls。

    参数：
        messages: 图状态里的 LangChain 消息序列。

    返回：
        tool_calls 的浅拷贝列表（每项含 name / args / id / type）；没有 AIMessage、
        或最后一条 AIMessage 没有 tool_calls 时返回空列表。

    异常：
        无。

    作用：
        审批节点与 tools 节点共用同一套“找本轮工具调用”的逻辑，避免两处解析不一致。
    """

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            return [dict(tool_call) for tool_call in (message.tool_calls or ())]
    return []


@dataclass(frozen=True, slots=True)
class PendingApprovalCall:
    """一条等待人工审批的工具调用（只含脱敏后的参数）。

    Attributes:
        call_id: 模型给这次调用分配的 ID。
        tool_name: 工具名。
        tool_tier: 工具分级字符串（write / dangerous）。
        arguments: 脱敏后的参数副本。
    """

    call_id: str
    tool_name: str
    tool_tier: str
    arguments: dict[str, Any]

    def to_payload(self) -> dict[str, Any]:
        """转成可 JSON 序列化的审批载荷项。

        参数：
            无。

        返回：
            {"call_id", "tool_name", "tool_tier", "arguments"} 字典。

        异常：
            无。

        作用：
            作为 interrupt(payload) 的内容返回给前端，也是接口层的响应结构。
        """

        return {
            "call_id": self.call_id,
            "tool_name": self.tool_name,
            "tool_tier": self.tool_tier,
            "arguments": self.arguments,
        }


ApprovalNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


def make_approval_node(
    registry: ToolRegistry,
    audit_store: AuditStore | None = None,
) -> ApprovalNode:
    """构造审批节点：本轮含 WRITE / DANGEROUS 工具调用时中断，等待人工批准或拒绝。

    参数：
        registry: 3.1 的工具注册表；按 ToolTier 找出需要审批的调用。
        audit_store: 审批审计仓库；生产路径必传（main.py 装配），单测可传 None 跳过落库。

    返回：
        异步节点函数 approval_node(state) -> {"approval": 审批决定, "approval_reason": 审批原因}。

    异常：
        无（构造时）；运行期 AuditStore 写库失败会向上抛出，由调用方统一降级。

    作用：
        interrupt 之前只做纯计算（恢复时节点会从头重跑，重复副作用会执行两遍）；
        审计写入放在 interrupt 之后，且仅在真正收到人工决定后执行一次。
    """

    async def approval_node(state: AgentState) -> dict[str, Any]:
        """审批节点本体：暂停等人工决定，恢复后记审计并返回决定。

        参数：
            state: 当前图状态；读取 messages / owner_id / request_id / thread_id。

        返回：
            {"approval": "approved" | "rejected", "approval_reason": 原因}；
            若本轮实际没有任何需要审批的调用（路由兜底），返回 approved。

        异常：
            Exception: 审计落库失败时原样上抛。

        作用：
            把“是否需要审批”与“审批什么参数”以脱敏载荷暴露给前端；
            决定由 Command(resume=恢复值) 带回，失败关闭（格式错误按拒绝）。
        """

        pending: list[PendingApprovalCall] = []
        for tool_call in last_tool_calls(state["messages"]):
            name = str(tool_call.get("name") or "")
            if not requires_approval(registry, name):
                continue
            raw_args = tool_call.get("args")
            pending.append(
                PendingApprovalCall(
                    call_id=str(tool_call.get("id") or ""),
                    tool_name=name,
                    tool_tier=registry.get_spec(name).tier.value,
                    arguments=mask_arguments(raw_args if isinstance(raw_args, Mapping) else {}),
                )
            )

        if not pending:
            # 正常情况下 route_after_agent 只在 needs_approval=True 时才路由到本节点，
            # 这里兜底放行，避免无审批需求的轮次被卡住
            return {"approval": APPROVAL_APPROVED, "approval_reason": ""}

        payload: dict[str, Any] = {
            "type": "approval_required",
            "thread_id": state.get("thread_id", ""),
            "calls": [item.to_payload() for item in pending],
        }
        # interrupt 之前的代码在恢复后会整体重跑：此处不能有任何写库、写缓存等副作用
        resume_value = interrupt(payload)
        approved, reason = parse_approval_decision(resume_value)
        decision = APPROVAL_APPROVED if approved else APPROVAL_REJECTED

        if audit_store is not None:
            for item in pending:
                await audit_store.record(
                    request_id=state.get("request_id"),
                    thread_id=state.get("thread_id", ""),
                    user_id=state["owner_id"],
                    call_id=item.call_id,
                    tool_name=item.tool_name,
                    tool_tier=item.tool_tier,
                    arguments=item.arguments,
                    decision=decision,
                    reason=reason or None,
                )
        logger.info(
            "approval_decided",
            thread_id=state.get("thread_id", ""),
            decision=decision,
            tool_names=[item.tool_name for item in pending],
        )
        return {"approval": decision, "approval_reason": reason}

    return approval_node


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """一条审计记录的查询结果。

    Attributes:
        id: 审计行主键。
        request_id: 触发审批的请求 ID；可为 None。
        thread_id: 带用户归属的线程 ID。
        user_id: 审批人。
        call_id: 工具调用 ID。
        tool_name: 被审批的工具名。
        tool_tier: 工具分级。
        arguments: 反序列化后的脱敏参数。
        decision: approved / rejected。
        reason: 审批原因；可为 None。
        decided_at: 审批决定时刻（UTC naive）。
    """

    id: int
    request_id: str | None
    thread_id: str
    user_id: str
    call_id: str
    tool_name: str
    tool_tier: str
    arguments: dict[str, Any]
    decision: str
    reason: str | None
    decided_at: datetime


class AuditStore:
    """agent_audit_log 表的读写仓库。"""

    def __init__(self, engine: AsyncEngine) -> None:
        """保存数据库引擎。

        参数：
            engine: 应用共享的 MySQL 异步引擎；构造时不连接。

        返回：
            无（构造函数）。

        异常：
            无。

        作用：
            与 1.x 的 UsageStore 同一模式：仓库只持有引擎，每次调用开一次事务。
        """

        self._engine = engine

    async def record(
        self,
        *,
        request_id: str | None,
        thread_id: str,
        user_id: str,
        call_id: str,
        tool_name: str,
        tool_tier: str,
        arguments: Mapping[str, Any],
        decision: str,
        reason: str | None = None,
    ) -> None:
        """写入一条审批审计记录。

        参数：
            request_id: 请求 ID；离线脚本可为 None。
            thread_id: 带用户归属的线程 ID。
            user_id: 审批人（JWT sub）。
            call_id: 工具调用 ID。
            tool_name: 工具名。
            tool_tier: 工具分级字符串。
            arguments: 脱敏后的参数（调用方保证已脱敏；这里只负责序列化与限长）。
            decision: APPROVAL_APPROVED 或 APPROVAL_REJECTED。
            reason: 审批原因；可为 None。

        返回：
            无。

        异常：
            ValueError: decision 不是 approved / rejected 时抛出。
            SQLAlchemyError: 数据库不可用或约束冲突时上抛，由调用方处理。

        副作用：
            向 agent_audit_log 插入一行；同时写 decided_at 与 created_at（UTC naive）。
        """

        if decision not in {APPROVAL_APPROVED, APPROVAL_REJECTED}:
            raise ValueError("decision 只能是 approved 或 rejected")
        serialized = json.dumps(dict(arguments), ensure_ascii=False)
        if len(serialized) > _AUDIT_ARGS_MAX_CHARS:
            # 脱敏后仍超长（模型塞了几千字参数）时硬截断，保证单行存储可控
            serialized = serialized[: _AUDIT_ARGS_MAX_CHARS - 12] + "…(已截断)}"
        now = utc_now()
        statement = insert(AgentAuditLog).values(
            request_id=request_id,
            thread_id=thread_id[:128],
            user_id=user_id[:64],
            call_id=call_id[:64],
            tool_name=tool_name[:64],
            tool_tier=tool_tier[:16],
            arguments_masked=serialized,
            decision=decision,
            reason=(reason[:APPROVAL_REASON_MAX_CHARS] if reason else None),
            decided_at=now,
            created_at=now,
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def list_for_user(
        self,
        user_id: str,
        *,
        thread_id: str | None = None,
        limit: int = 50,
    ) -> list[AuditEntry]:
        """查询某个用户的审批审计记录（按决定时刻倒序）。

        参数：
            user_id: 当前登录用户；只查询这个用户的记录，不接受客户端传入他人 ID。
            thread_id: 可选，只查某个线程（带用户归属的完整 thread_id）。
            limit: 最多返回条数，必须在 1–200 之间。

        返回：
            AuditEntry 列表；没有记录时为空列表。

        异常：
            ValueError: limit 越界时抛出。

        副作用：
            读一次数据库。
        """

        if limit < 1 or limit > 200:
            raise ValueError("limit 必须在 1 到 200 之间")
        statement = (
            select(AgentAuditLog)
            .where(AgentAuditLog.user_id == user_id)
            .order_by(AgentAuditLog.decided_at.desc(), AgentAuditLog.id.desc())
            .limit(limit)
        )
        if thread_id is not None:
            statement = statement.where(AgentAuditLog.thread_id == thread_id)
        async with self._engine.connect() as connection:
            rows = (await connection.execute(statement)).all()
        entries: list[AuditEntry] = []
        for row in rows:
            try:
                arguments = json.loads(row.arguments_masked)
            except json.JSONDecodeError:
                arguments = {"_unparsable": True}
            entries.append(
                AuditEntry(
                    id=int(row.id),
                    request_id=row.request_id,
                    thread_id=row.thread_id,
                    user_id=row.user_id,
                    call_id=row.call_id,
                    tool_name=row.tool_name,
                    tool_tier=row.tool_tier,
                    arguments=arguments if isinstance(arguments, dict) else {},
                    decision=row.decision,
                    reason=row.reason,
                    decided_at=row.decided_at,
                )
            )
        return entries
