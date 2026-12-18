# 文件：app/models/usage.py
"""LLM 用量表。

职责：
    把一次完成的流式请求的 token、费用、延迟、字符数写入数据库，供按天/按用户聚合。

边界：
    不做计费（价格表与 cost 计算在 app.llm.usage）；
    不做报表接口（app.api.routes.usage 负责）。

依赖：
    SQLAlchemy 2.0 ORM、app.models.base。
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from sqlalchemy import BigInteger, DateTime, Index, Integer, Numeric, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utc_now


class UsageRecord(Base):
    """一次请求的用量记录。

    Attributes:
        id: 自增主键；SQLite 测试时降级为 INTEGER，保证自增可用。
        request_id: 请求 ID；与 user_id 组成唯一约束，实现用户级幂等。
        user_id: JWT subject。
        session_id: 会话 ID；无状态请求为 None。
        model: 上游返回的模型名。
        key_alias: 本次使用的 Key 别名，用于成本归因。
        prompt_tokens: 输入 token 数。
        completion_tokens: 输出 token 数（含思考）。
        cache_hit_tokens: 输入中命中缓存的 token 数。
        cost_cny: 成本（人民币，6 位小数）。
        ttft_ms: 首个正文字符的延迟；无正文时为 None。
        stream_duration_ms: 正文流时长；无正文时为 None。
        latency_ms: 从流开始到收尾的总耗时。
        content_chars: 正文字符数。
        reasoning_chars: 思考字符数（不保存思考文本）。
        created_at: 记录的创建时刻（UTC naive）。
    """

    __tablename__ = "llm_usage"

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"),
        primary_key=True,
        autoincrement=True,
    )
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    key_alias: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cache_hit_tokens: Mapped[int] = mapped_column(Integer, nullable=False)
    cost_cny: Mapped[Decimal] = mapped_column(Numeric(12, 6), nullable=False)
    ttft_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stream_duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    content_chars: Mapped[int] = mapped_column(Integer, nullable=False)
    reasoning_chars: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=utc_now,
    )

    __table_args__ = (
        UniqueConstraint("user_id", "request_id", name="uq_llm_usage_user_request"),
        Index("ix_llm_usage_user_created", "user_id", "created_at"),
        Index("ix_llm_usage_model_created", "model", "created_at"),
        Index("ix_llm_usage_key_created", "key_alias", "created_at"),
    )
