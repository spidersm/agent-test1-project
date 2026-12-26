# 文件：app/workers/celery_app.py
"""Celery 应用配置与错峰调度辅助。

职责：
    创建 Celery 实例，配置 Redis broker/result、JSON 序列化、任务超时、
    acks_late、prefetch=1 与 worker 并发；提供错峰时间计算函数。

边界：
    不 import 任务实现（由 include 延迟加载），避免 API 进程加载 fastembed / Qdrant；
    不执行解析和入库；不引入 Celery Beat。

依赖：
    celery、app.core.config.Settings。
"""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Any, Final
from urllib.parse import quote
from zoneinfo import ZoneInfo

from celery import Celery

from app.core.config import Settings, get_settings

# 唯一任务队列名；API 投递与 worker 消费共用。
INGEST_QUEUE: Final[str] = "rag-ingest"
# 官方优惠时段（北京时间）：00:30（含）到 08:30（不含）。
_OFFPEAK_TZ: Final[ZoneInfo] = ZoneInfo("Asia/Shanghai")
_OFFPEAK_START: Final[time] = time(hour=0, minute=30)
_OFFPEAK_END: Final[time] = time(hour=8, minute=30)
# visibility_timeout 必须比硬超时长；多留 10 分钟给状态回写与网络抖动。
_VISIBILITY_TIMEOUT_MARGIN_S: Final[int] = 600


def _redis_url(settings: Settings, *, db: int) -> str:
    """构造 Celery 使用的 Redis URL。

    参数：
        settings: 应用配置，提供 redis_host / redis_port / redis_password。
        db: Redis 库编号；必须与 app 的 redis_db 区分。

    返回：
        redis://[:password@]host:port/db 形式的 URL；密码为空时省略认证段。

    副作用：
        无；返回值可能包含密码，禁止写日志。
    """

    password = settings.redis_password.get_secret_value()
    auth = f":{quote(password, safe='')}@" if password else ""
    return f"redis://{auth}{settings.redis_host}:{settings.redis_port}/{db}"


def _build_celery(settings: Settings) -> Celery[Any]:
    """按配置构造 Celery 实例。

    参数：
        settings: 应用配置，提供 Redis 连接、任务超时与并发参数。

    返回：
        已完成 conf.update 的 Celery 实例。

    副作用：
        构造时不会连接 Redis；首次 send_task / worker 启动时才连接。
    """

    app = Celery(
        "agent-lab",
        broker=_redis_url(settings, db=settings.celery_broker_db),
        backend=_redis_url(settings, db=settings.celery_result_db),
        include=["app.workers.ingest"],
    )
    app.conf.update(
        # 只接受 JSON，禁止 pickle：避免 broker 数据被反序列化成任意对象
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        # 统一用 UTC 存储；错峰时间在调度时显式换算到 Asia/Shanghai
        timezone="UTC",
        enable_utc=True,
        task_default_queue=INGEST_QUEUE,
        # 先不主动 ack，worker 崩溃后任务可重投；代价是任务可能执行两次，
        # 因此摄取任务必须幂等（2.2 的 chunk_hash 已保证）
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        # 一次只预取少量任务，避免慢摄取任务占满内存
        worker_prefetch_multiplier=1,
        # Redis transport 的未 ack 可见性超时必须大于硬超时，防止长任务被提前重投；
        # 代价是 worker 进程整体被杀后要等这个超时才重投
        broker_transport_options={
            "visibility_timeout": settings.ingest_time_limit_s + _VISIBILITY_TIMEOUT_MARGIN_S,
        },
        broker_connection_retry_on_startup=True,
        # 软超时给任务清理机会，硬超时由 worker 强杀；两者的关系在 Settings 校验
        task_soft_time_limit=settings.ingest_soft_time_limit_s,
        task_time_limit=settings.ingest_time_limit_s,
        # 结果保留周期与状态 TTL 一致，避免结果永久占内存
        result_expires=settings.kb_task_status_ttl_s,
        worker_concurrency=settings.ingest_worker_concurrency,
    )
    return app


def next_offpeak_start(now: datetime) -> datetime:
    """返回 now 之后（含 now）最近的优惠时段起点。

    参数：
        now: 带时区的时间；naive 时间会抛 ValueError。

    返回：
        Asia/Shanghai 时区的 datetime：
        - 当前在 [00:30, 08:30) 内：返回 now；
        - 早于 00:30：返回当天 00:30；
        - >= 08:30：返回次日 00:30。
    """

    if now.tzinfo is None:
        raise ValueError("now 必须是带时区的时间")
    local = now.astimezone(_OFFPEAK_TZ)
    current = local.timetz().replace(tzinfo=None)
    if _OFFPEAK_START <= current < _OFFPEAK_END:
        return local
    if current < _OFFPEAK_START:
        return local.replace(hour=0, minute=30, second=0, microsecond=0)
    tomorrow = local + timedelta(days=1)
    return tomorrow.replace(hour=0, minute=30, second=0, microsecond=0)


def resolve_offpeak_eta(*, offpeak: bool, now: datetime) -> datetime | None:
    """计算任务是否需要延迟到优惠时段。

    参数：
        offpeak: True 表示批量/离线任务，应尽量在优惠时段调度。
        now: 带时区的时间。

    返回：
        - offpeak=False 或当前已在优惠时段：返回 None（立即调度）；
        - offpeak=True 且当前不在优惠时段：返回下一个优惠时段起点的 aware datetime。

    异常：
        ValueError: offpeak=True 且 now 为 naive 时间时抛出。
    """

    if not offpeak:
        return None
    if now.tzinfo is None:
        raise ValueError("now 必须是带时区的时间")
    local = now.astimezone(_OFFPEAK_TZ)
    in_window = _OFFPEAK_START <= local.timetz().replace(tzinfo=None) < _OFFPEAK_END
    if in_window:
        return None
    return next_offpeak_start(local)


_settings = get_settings()
celery_app = _build_celery(_settings)
