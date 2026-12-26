# 文件：app/api/routes/kb.py
"""知识库摄取路由。

职责：
    接收文档上传并流式落盘，创建 pending 状态后投递 Celery 任务；
    提供任务状态查询接口。

边界：
    不在请求线程里解析/编码；不直接调用 Indexer；不提供检索接口（2.4）；
    不做任务归属校验（6.2 统一做）。

依赖：
    FastAPI、app.workers.celery_app、app.workers.status、app.schemas.kb。
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi import status as http_status

from app.api.deps import get_current_user
from app.core.errors import InvalidArgumentError, NotFoundError, ServiceDegradedError
from app.schemas.kb import DocumentAccepted, IngestState, IngestStatus
from app.workers.celery_app import INGEST_QUEUE, celery_app, resolve_offpeak_eta
from app.workers.status import TaskStatusStore

router = APIRouter(prefix="/v1/kb", tags=["kb"])

# 与 2.1 的 loader 支持格式保持一致；新增格式时两处同步。
_ALLOWED_SUFFIXES: Final[frozenset[str]] = frozenset({".pdf", ".docx", ".md", ".markdown"})
_INGEST_TASK_NAME: Final[str] = "kb.ingest_document"


def _enqueue_ingest(
    *,
    task_id: str,
    source_path: Path,
    doc_id: str,
    version: str,
    title: str | None,
    eta: datetime | None,
) -> None:
    """把摄取任务投递到 Celery。

    参数：
        task_id: 预先创建的任务 ID，与状态 key 一致。
        source_path: 已落盘的文件路径；API 与 worker 共享该路径。
        doc_id: 业务文档 ID。
        version: 文档版本号。
        title: 可选标题。
        eta: 错峰调度时间；None 表示立即执行。

    返回：
        无。

    异常：
        Exception: broker 不可用或序列化失败时由 Celery 抛出。

    作用：
        同步连接 Redis broker 并发送消息；调用方应放到线程里执行，避免阻塞事件循环。
    """

    celery_app.send_task(
        _INGEST_TASK_NAME,
        kwargs={
            "source_path": str(source_path),
            "doc_id": doc_id,
            "version": version,
            "title": title,
        },
        task_id=task_id,
        eta=eta,
        queue=INGEST_QUEUE,
    )


def _get_status_store(request: Request) -> TaskStatusStore:
    """从 app.state 构造任务状态仓库。

    参数：
        request: 当前请求；从 app.state.settings 与 app.state.redis 取值。

    返回：
        TaskStatusStore 实例。

    异常：
        ServiceDegradedError: 应用没有初始化 Redis（通常在 test 或生命周期未执行时）。

    副作用：
        无网络 IO；构造时不连接 Redis。
    """

    redis = getattr(request.app.state, "redis", None)
    if redis is None:
        raise ServiceDegradedError("任务状态存储未初始化")
    settings = request.app.state.settings
    return TaskStatusStore(redis, ttl_s=settings.kb_task_status_ttl_s)


def _remove_task_dir(task_dir: Path) -> None:
    """删除本次上传的临时目录。

    参数：
        task_dir: 任务专属目录。

    返回：
        无。

    副作用：
        递归删除目录；目录不存在或删除失败不抛异常。
    """

    shutil.rmtree(task_dir, ignore_errors=True)


# @router.post：FastAPI 装饰器，注册 POST /v1/kb/documents；
# 执行时机：收到 multipart 上传请求、通过鉴权依赖后。
@router.post(
    "/documents",
    response_model=DocumentAccepted,
    status_code=http_status.HTTP_202_ACCEPTED,
    summary="上传文档并异步入库",
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(description="PDF / DOCX / Markdown 文件")],
    doc_id: Annotated[str, Form(min_length=1, max_length=128)],
    user_id: Annotated[str, Depends(get_current_user)],
    version: Annotated[str, Form(min_length=1, max_length=64)] = "1",
    title: Annotated[str | None, Form(max_length=256)] = None,
    offpeak: Annotated[bool, Form()] = False,
) -> DocumentAccepted:
    """上传文档并投递异步摄取任务。

    参数：
        request: 当前请求；用于取 settings 与 app.state.redis。
        file: 上传文件；只支持 PDF / DOCX / Markdown。
        doc_id: 业务文档 ID；跨版本稳定，不能为空。
        user_id: Bearer JWT 的 sub，由依赖注入；不能由客户端参数覆盖。
        version: 文档版本号，默认 "1"。
        title: 可选标题；为空时由解析器按文件名推断。
        offpeak: 是否作为批量任务延迟到优惠时段调度。

    返回：
        DocumentAccepted（202）：包含 task_id、doc_id、version、
        pending 状态与 scheduled_for。

    异常：
        InvalidArgumentError: 文件类型不支持、文件名不合法、超过大小上限、
            doc_id/version 为空。
        ServiceDegradedError: Redis 状态存储或 Celery 入队不可用。
        Unauthenticated: 缺少或无效的 Bearer token（依赖中抛出）。

    作用：
        在 KB_UPLOAD_DIR 下写文件；写 Redis pending 状态；发送 Celery 任务。
    """

    settings = request.app.state.settings

    try:
        store = _get_status_store(request)
        normalized_doc_id = doc_id.strip()
        normalized_version = version.strip()
        normalized_title = title.strip() if title is not None else None
        if not normalized_doc_id:
            raise InvalidArgumentError("doc_id 不能为空")
        if not normalized_version:
            raise InvalidArgumentError("version 不能为空")
        if normalized_title == "":
            normalized_title = None

        original_name = Path((file.filename or "").replace("\\", "/")).name
        if (
            not original_name
            or original_name in {".", ".."}
            or "\x00" in original_name
            or len(original_name) > 200
        ):
            raise InvalidArgumentError("文件名不合法或过长")
        suffix = Path(original_name).suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            raise InvalidArgumentError(f"不支持的文件类型：{suffix or '(无扩展名)'}")

        task_id = uuid.uuid4().hex
        # task_dir = Path(settings.kb_upload_dir).expanduser().resolve() / task_id
        task_dir = await asyncio.to_thread(
            lambda: Path(settings.kb_upload_dir).expanduser().resolve() / task_id
        )
        target_path = task_dir / original_name

        try:
            await asyncio.to_thread(task_dir.mkdir, parents=True, exist_ok=True)
            size = 0
            with target_path.open("wb") as output:
                while True:
                    chunk = await file.read(settings.kb_upload_chunk_bytes)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings.kb_max_upload_bytes:
                        raise InvalidArgumentError(
                            f"文件超过最大限制：{settings.kb_max_upload_bytes} 字节"
                        )
                    await asyncio.to_thread(output.write, chunk)

            await store.create_pending(task_id, normalized_doc_id)
            eta = resolve_offpeak_eta(offpeak=offpeak, now=datetime.now(UTC))
            try:
                await asyncio.to_thread(
                    _enqueue_ingest,
                    task_id=task_id,
                    source_path=target_path,
                    doc_id=normalized_doc_id,
                    version=normalized_version,
                    title=normalized_title,
                    eta=eta,
                )
            except Exception as exc:
                await store.mark_failed(
                    task_id,
                    normalized_doc_id,
                    message="任务入队失败",
                    retries=0,
                    error="任务队列暂不可用",
                )
                raise ServiceDegradedError("任务队列暂不可用，请稍后重试") from exc
        except Exception:
            # 上传、写状态或入队失败都要清掉本次临时目录，避免留下孤儿文件
            await asyncio.to_thread(_remove_task_dir, task_dir)
            raise

        return DocumentAccepted(
            task_id=task_id,
            doc_id=normalized_doc_id,
            version=normalized_version,
            state=IngestState.PENDING,
            scheduled_for=eta,
        )
    finally:
        await file.close()


# @router.get：FastAPI 装饰器，注册 GET /v1/kb/tasks/{task_id}；
# 执行时机：客户端轮询进度时。
@router.get(
    "/tasks/{task_id}",
    response_model=IngestStatus,
    summary="查询摄取进度",
)
async def get_ingest_status(
    task_id: str,
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
) -> IngestStatus:
    """查询摄取任务状态。

    参数：
        task_id: 上传接口返回的 Celery 任务 ID。
        request: 当前请求；用于取状态仓库。
        user_id: Bearer JWT 的 sub（依赖注入，本步只保证必须登录）。

    返回：
        IngestStatus；包含 state / message / retries / error / updated_at。

    异常：
        NotFoundError: 任务 ID 不存在或状态已过期。
        ServiceDegradedError: Redis 状态存储未初始化。
    """

    store = _get_status_store(request)
    status_record = await store.get(task_id)
    if status_record is None:
        raise NotFoundError("任务不存在或已过期")
    return status_record
