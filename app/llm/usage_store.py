# 文件：app/llm/usage_store.py
"""用量持久化与按日聚合。

职责：
    1) 把一次完成的流式请求的用量写入 llm_usage；
    2) 按用户与 UTC 自然日聚合 token 与成本。

边界：
    不做计费规则（app.llm.usage 负责 cost 计算）；
    不做报表、图表、CSV 导出。

依赖：
    SQLAlchemy AsyncEngine、app.models.usage、app.llm.usage。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

from sqlalchemy import func, insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from app.llm.usage import TokenUsage
from app.models.base import utc_now
from app.models.usage import UsageRecord

_COST_QUANT = Decimal("0.000001")


@dataclass(frozen=True)
class DailyUsageSummary:
    """某一天的聚合结果。

    Attributes:
        requests: 完成的请求数。
        prompt_tokens: 输入 token 总数。
        completion_tokens: 输出 token 总数。
        cache_hit_tokens: 输入命中缓存 token 总数。
        cost_cny: 人民币成本总和（6 位小数）。
    """

    requests: int
    prompt_tokens: int
    completion_tokens: int
    cache_hit_tokens: int
    cost_cny: Decimal

    @property
    def total_tokens(self) -> int:
        """输入与输出 token 之和。"""

        return self.prompt_tokens + self.completion_tokens


class UsageStore:
    """llm_usage 表的读写仓库。

    Attributes:
        _engine: 应用共享的异步引擎。
    """

    def __init__(self, engine: AsyncEngine) -> None:
        """保存引擎。

        参数：
            engine: 应用共享的 MySQL 异步引擎；构造时不连接。

        返回：
            无。
        """

        self._engine = engine

    async def record(
        self,
        *,
        user_id: str,
        request_id: str,
        session_id: str | None,
        model: str,
        key_alias: str,
        usage: TokenUsage,
        cost_cny: Decimal,
        ttft_ms: int | None,
        stream_duration_ms: int | None,
        latency_ms: int,
        content_chars: int,
        reasoning_chars: int,
    ) -> None:
        """写入一条用量记录。

        参数：
            user_id: JWT subject。
            request_id: 请求 ID；与 user_id 组成唯一键。
            session_id: 会话 ID；无状态请求传 None。
            model: 实际模型名。
            key_alias: 本次使用的 Key 别名。
            usage: token 用量。
            cost_cny: 本次成本（Decimal）。
            ttft_ms: 首个正文字符延迟；没有正文时传 None。
            stream_duration_ms: 正文流时长；没有正文时传 None。
            latency_ms: 总耗时。
            content_chars: 正文字符数。
            reasoning_chars: 思考字符数。

        返回：
            无。

        异常：
            SQLAlchemyError / IntegrityError: 数据库不可用或同一用户重复 request_id；
                                          由调用方记录并告警。

        副作用：
            打开一次数据库事务并插入一行；created_at 在构造时固定为当前 UTC。
        """

        statement = insert(UsageRecord).values(
            user_id=user_id,
            request_id=request_id,
            session_id=session_id,
            model=model,
            key_alias=key_alias,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            cache_hit_tokens=usage.cache_hit_tokens,
            cost_cny=cost_cny.quantize(_COST_QUANT),
            ttft_ms=ttft_ms,
            stream_duration_ms=stream_duration_ms,
            latency_ms=latency_ms,
            content_chars=content_chars,
            reasoning_chars=reasoning_chars,
            created_at=utc_now(),
        )
        async with self._engine.begin() as connection:
            await connection.execute(statement)

    async def daily_summary(
        self,
        user_id: str,
        *,
        day: date | None = None,
    ) -> DailyUsageSummary:
        """聚合某个用户某一天（UTC 自然日）的用量。

        参数：
            user_id: JWT subject。
            day: 统计日；不传时取当前 UTC 日期。

        返回：
            DailyUsageSummary；没有任何记录时所有计数为 0、成本为 0.000000。

        副作用：
            读取数据库；每次调用执行一条聚合查询。
        """

        target_day = day if day is not None else datetime.now(UTC).date()
        # MySQL DATETIME 不保存时区；这里与写入端一样使用 UTC naive 边界
        start = datetime.combine(target_day, time.min)
        end = start + timedelta(days=1)

        statement = select(
            func.count(),
            func.coalesce(func.sum(UsageRecord.prompt_tokens), 0),
            func.coalesce(func.sum(UsageRecord.completion_tokens), 0),
            func.coalesce(func.sum(UsageRecord.cache_hit_tokens), 0),
            func.coalesce(func.sum(UsageRecord.cost_cny), 0),
        ).where(
            UsageRecord.user_id == user_id,
            UsageRecord.created_at >= start,
            UsageRecord.created_at < end,
        )

        async with self._engine.connect() as connection:
            row = (await connection.execute(statement)).one()

        raw_cost = row[4] if row[4] is not None else Decimal("0")
        cost = raw_cost if isinstance(raw_cost, Decimal) else Decimal(str(raw_cost))
        return DailyUsageSummary(
            requests=int(row[0] or 0),
            prompt_tokens=int(row[1] or 0),
            completion_tokens=int(row[2] or 0),
            cache_hit_tokens=int(row[3] or 0),
            cost_cny=cost.quantize(_COST_QUANT),
        )
