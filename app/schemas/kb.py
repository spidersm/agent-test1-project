# 文件：app/schemas/kb.py
"""知识库接口与任务状态的数据模型。

职责：
    定义上传响应、任务状态快照、问答请求/响应（含引用）与删除响应以及状态枚举；
    API 与 worker 共用这些结构。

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


class KbQueryRequest(BaseModel):
    """知识库问答请求。

    Attributes:
        question: 用户问题，1–1000 字符。
        doc_ids: 只在这些文档 ID 内检索；None 表示不限，传入时 1–50 个非空 ID。
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    doc_ids: list[str] | None = Field(default=None, min_length=1, max_length=50)


class CitationOut(BaseModel):
    """回答里的一条引用来源。

    Attributes:
        index: 回答中使用的引用编号（从 1 开始）。
        doc_id: 业务文档 ID。
        title: 文档标题。
        source: 原始文件名。
        version: 文档版本。
        page: 1-based 页码。
        heading_path: 标题路径。
        chunk_hash: 片段内容哈希，可回溯到 Qdrant 点。
        text: 片段原文，供前端展示引用卡片。
    """

    model_config = ConfigDict(frozen=True)

    index: int
    doc_id: str
    title: str
    source: str
    version: str
    page: int
    heading_path: list[str]
    chunk_hash: str
    text: str


class KbAnswerResponse(BaseModel):
    """知识库问答接口的响应。

    Attributes:
        answer: 回答文本；拒答时为固定拒答文本。
        refused: 是否拒答。
        failure: 未通过的原因（取值见 app.rag.answer.AnswerFailure）；通过为 None。
        coverage: 逐句引用覆盖率（0–1）。
        citations: 被实际引用的来源；拒答时为空列表。
    """

    model_config = ConfigDict(frozen=True)

    answer: str
    refused: bool
    failure: str | None
    coverage: float
    citations: list[CitationOut]


class DocumentDeleted(BaseModel):
    """删除文档接口的响应。

    Attributes:
        doc_id: 被删除的文档 ID。
        deleted_chunks: 实际删除的向量块数；文档不存在时为 0。
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    deleted_chunks: int = Field(ge=0)
