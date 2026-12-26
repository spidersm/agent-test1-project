# 文件：app/schemas/kb.py
"""知识库接口与任务状态的数据模型。

职责：
    定义上传响应、任务状态快照和状态枚举；API 与 worker 共用这些结构。

边界：
    不做 IO、不定义 Redis key、不实现任务调度。

依赖：
    pydantic、标准库 datetime/enum。
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class IngestState(StrEnum):
    """摄取任务状态机：pending -> parsing -> embedding -> done/failed。"""

    PENDING = "pending"
    PARSING = "parsing"
    EMBEDDING = "embedding"
    DONE = "done"
    FAILED = "failed"


class DocumentAccepted(BaseModel):
    """上传接口的 202 响应。

    Attributes:
        task_id: Celery 任务 ID，也是状态查询的 key。
        doc_id: 业务文档 ID。
        version: 文档版本号。
        state: 初始状态，固定为 pending。
        scheduled_for: 错峰调度时间；立即执行时为 None。
    """

    model_config = ConfigDict(frozen=True)

    task_id: str
    doc_id: str
    version: str
    state: IngestState = IngestState.PENDING
    scheduled_for: datetime | None = None


class IngestStatus(BaseModel):
    """任务状态查询接口的响应快照。

    Attributes:
        task_id: 任务 ID。
        doc_id: 文档 ID。
        state: 当前状态。
        message: 给用户看的状态说明。
        retries: 已发生的重试次数。
        error: 终态错误短文本；没有错误时为 None。
        updated_at: 最近一次状态更新的 UTC 时间。
    """

    model_config = ConfigDict(frozen=True)

    task_id: str
    doc_id: str
    state: IngestState
    message: str
    retries: int = Field(default=0, ge=0)
    error: str | None = None
    updated_at: datetime
