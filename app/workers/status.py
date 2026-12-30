# 文件：app/workers/status.py
"""摄取任务状态与死信。

职责：
    把任务状态写入 Redis Hash 并设置 TTL；读取状态；
    把最终失败写入死信列表。状态机固定为 pending -> parsing -> embedding -> done/failed。

边界：
    不执行任务、不做重试调度（由 Celery 负责）、不保存文档正文；
    API 与 worker 共用本模块，避免两边拼错 key 与字段。

依赖：
    redis.asyncio、app.schemas.kb、标准库 datetime/json。
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Final

from redis.asyncio import Redis

from app.schemas.kb import IngestState, IngestStatus

# API 与 worker 必须使用同一套 key 前缀。
_STATUS_KEY_PREFIX: Final[str] = "kb:task:"
_DEAD_LETTER_KEY: Final[str] = "kb:ingest:dead_letter"
_DEAD_LETTER_MAX_ITEMS: Final[int] = 1000


def status_key(task_id: str) -> str:
    """拼出任务状态 Hash 的 Redis key。

    参数：
        task_id: Celery 任务 ID，非空字符串。

    返回：
        "kb:task:{task_id}"。
    """

    return f"{_STATUS_KEY_PREFIX}{task_id}"


def dead_letter_key() -> str:
    """返回死信列表的 Redis key。

    返回：
        "kb:ingest:dead_letter"。
    """

    return _DEAD_LETTER_KEY


def _now_iso() -> str:
    """返回当前 UTC 时间的 ISO8601 字符串。

    返回：
        带 +00:00 时区偏移的 ISO8601 字符串。
    """

    return datetime.now(UTC).isoformat()


class TaskStatusStore:
    """任务状态的 Redis 读写。

    状态记录存成 Hash，字段固定；每次写入都刷新 TTL，避免终态记录永久占内存。
    """

    def __init__(self, redis: Redis, *, ttl_s: int) -> None:
        """创建状态仓库。

        参数：
            redis: 异步 Redis 客户端；API 用 app.state.redis，worker 用独立客户端。
            ttl_s: 状态记录保留秒数，必须大于 0。

        返回：
            无。

        异常：
            ValueError: ttl_s <= 0 时抛出。

        副作用：
            无网络 IO；首次读写才连接 Redis。
        """

        if ttl_s <= 0:
            raise ValueError("ttl_s 必须大于 0")
        self._redis = redis
        self._ttl_s = ttl_s

    async def create_pending(self, task_id: str, doc_id: str) -> None:
        """写入任务的初始 pending 状态。

        参数：
            task_id: 任务 ID。
            doc_id: 文档 ID。

        返回：
            无。

        副作用：
            写入 Redis Hash 并设置 TTL。
        """

        await self.set_stage(
            task_id,
            doc_id,
            IngestState.PENDING,
            message="已接收，等待处理",
            retries=0,
        )

    async def set_stage(
        self,
        task_id: str,
        doc_id: str,
        state: IngestState,
        *,
        message: str,
        retries: int = 0,
        error: str | None = None,
    ) -> None:
        """写入/覆盖任务的当前阶段。

        参数：
            task_id: 任务 ID。
            doc_id: 文档 ID。
            state: 新状态，必须是 IngestState 成员。
            message: 给用户看的状态说明；不能放堆栈或内部异常文本。
            retries: 已发生的重试次数，必须 >= 0。
            error: 终态错误说明；None 或空字符串表示没有错误。

        返回：
            无。

        异常：
            ValueError: retries < 0 时抛出。

        副作用：
            写入 Redis Hash 并刷新 TTL；会整体覆盖任务状态字段。
        """

        if retries < 0:
            raise ValueError("retries 不能小于 0")
        key = status_key(task_id)
        # 此处为非原子化操作，虽然失败窗口崩溃概率极低，但还是存在风险，后续可优化todo
        await self._redis.hset(
            key,
            mapping={
                "task_id": task_id,
                "doc_id": doc_id,
                "state": state.value,
                "message": message,
                "retries": str(retries),
                "error": error or "",
                "updated_at": _now_iso(),
            },
        )
        await self._redis.expire(key, self._ttl_s)

    async def mark_failed(
        self,
        task_id: str,
        doc_id: str,
        *,
        message: str,
        retries: int,
        error: str | None,
    ) -> None:
        """把任务标记为 failed。

        参数：
            task_id: 任务 ID。
            doc_id: 文档 ID。
            message: 给用户的状态说明。
            retries: 已发生的重试次数。
            error: 失败原因摘要；不能包含内部堆栈。

        返回：
            无。

        副作用：
            写入 Redis Hash 并刷新 TTL。
        """

        await self.set_stage(
            task_id,
            doc_id,
            IngestState.FAILED,
            message=message,
            retries=retries,
            error=error,
        )

    async def get(self, task_id: str) -> IngestStatus | None:
        """读取任务状态快照。

        参数：
            task_id: 任务 ID。

        返回：
            IngestStatus；key 不存在时返回 None。

        异常：
            ValueError: 记录存在但字段损坏（无法解析 state/retries/updated_at）时抛出。

        副作用：
            只读 Redis。
        """

        raw = await self._redis.hgetall(status_key(task_id))
        if not raw:
            return None
        try:
            return IngestStatus(
                task_id=raw["task_id"],
                doc_id=raw["doc_id"],
                state=IngestState(
                    raw["state"].decode() if isinstance(raw["state"], bytes) else raw["state"]
                ),
                message=raw.get("message", ""),
                retries=int(raw.get("retries", "0")),
                error=raw.get("error") or None,
                updated_at=datetime.fromisoformat(
                    raw["updated_at"].decode()
                    if isinstance(raw["updated_at"], bytes)
                    else raw["updated_at"]
                ),
            )
        except (KeyError, ValueError) as exc:
            raise ValueError("任务状态记录损坏") from exc

    async def add_dead_letter(
        self,
        *,
        task_id: str,
        doc_id: str,
        retries: int,
        error: str,
    ) -> None:
        """把最终失败任务写入死信列表。

        参数：
            task_id: 任务 ID。
            doc_id: 文档 ID。
            retries: 最终重试次数。
            error: 内部排障用的错误摘要（类型 + 消息），只进 Redis，不回给用户。

        返回：
            无。

        副作用：
            LPUSH 一条 JSON 并 LTRIM(列表修剪) 保留最近 1000 条；死信列表无 TTL。
        """

        payload = {
            "task_id": task_id,
            "doc_id": doc_id,
            "retries": retries,
            "error": error,
            "failed_at": _now_iso(),
        }
        key = dead_letter_key()
        await self._redis.lpush(key, json.dumps(payload, ensure_ascii=False))
        await self._redis.ltrim(key, 0, _DEAD_LETTER_MAX_ITEMS - 1)
