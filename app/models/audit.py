# 文件：app/models/audit.py
"""Agent 审批审计表与用户长期记忆表的 ORM 模型。

职责：
    1) AgentAuditLog：记录每一次人工审批决定（谁、何时、哪个工具、脱敏后的参数、批准/拒绝）；
    2) AgentUserMemory：用户长期偏好的权威存储（MySQL），向量副本由 app.agent.memory 写入 Qdrant。

边界：
    不做审批决策（app.agent.approval 负责）；不做向量化与召回（app.agent.memory 负责）；
    不保存工具参数原文（入库前必须脱敏）；不保存对话原文。

依赖：
    SQLAlchemy 2.0 ORM、app.models.base。
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import BigInteger, DateTime, Index, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utc_now


class AgentAuditLog(Base):
    """一条人工审批审计记录。

    Attributes:
        id: 自增主键；SQLite 测试时降级为 INTEGER，保证自增可用。
        request_id: 触发审批的请求 ID；离线脚本可为 None。
        thread_id: 带用户归属的线程 ID（user_id:thread_id）。
        user_id: 审批人（JWT sub）。
        call_id: 模型给这次工具调用的 ID。
        tool_name: 被审批的工具名。
        tool_tier: 工具分级（write / dangerous）。
        arguments_masked: 脱敏后的参数 JSON 文本（敏感键为 ***，手机号/邮箱被打码）。
        decision: 审批决定：approved / rejected。
        reason: 审批人填写的原因（已脱敏、限长），可为 None。
        decided_at: 审批决定时刻（UTC naive）。
        created_at: 记录写入时刻（UTC naive）。
    """

    __tablename__ = "agent_audit_log"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    call_id: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    tool_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    arguments_masked: Mapped[str] = mapped_column(Text, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(200), nullable=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_agent_audit_user_created", "user_id", "created_at"),
        Index("ix_agent_audit_thread_created", "thread_id", "created_at"),
        Index("ix_agent_audit_tool_created", "tool_name", "created_at"),
    )


class AgentUserMemory(Base):
    """一条用户长期偏好：MySQL 是权威数据，Qdrant 只保存它的向量副本。

    Attributes:
        id: 自增主键；SQLite 测试时降级为 INTEGER。
        owner_id: 偏好所属用户（JWT sub）；不同用户互不可见。
        memory_key: 偏好键（如 reply_style）；同一用户下唯一，重复写入即覆盖。
        content: 偏好正文，不超过 500 字符。
        source_thread_id: 写入（或最近一次更新）这条偏好的线程 ID，可为 None。
        created_at: 首次写入时刻（UTC naive）。
        updated_at: 最近一次覆盖时刻（UTC naive）。
    """

    __tablename__ = "agent_user_memory"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    owner_id: Mapped[str] = mapped_column(String(64), nullable=False)
    memory_key: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(String(500), nullable=False)
    source_thread_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utc_now)

    __table_args__ = (
        UniqueConstraint("owner_id", "memory_key", name="uq_agent_memory_owner_key"),
        Index("ix_agent_memory_owner_updated", "owner_id", "updated_at"),
    )
