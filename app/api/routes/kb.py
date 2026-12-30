# 文件：app/api/routes/kb.py
"""知识库摄取路由：上传、进度查询、带引用问答与删除文档。

职责：
    接收文档上传并流式落盘，创建 pending 状态后投递 Celery 任务；
    提供任务状态查询、带引用的知识库问答、按文档级联删除向量的接口。

边界：
    不在请求线程里解析/编码；不做任务归属与删除权限校验（6.2 统一做）；
    检索、重排与引用校验由 2.4/2.5 的 Retriever、RagAnswerer、citation 负责。

依赖：
    FastAPI、app.workers.celery_app、app.workers.status、app.schemas.kb、
    app.rag.answer、app.rag.indexer、app.rag.retriever、app.rag.citation。
"""

from __future__ import annotations

import asyncio
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Final, cast

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi import status as http_status

from app.api.deps import get_current_user
from app.core.errors import AppError, InvalidArgumentError, NotFoundError, ServiceDegradedError
from app.core.logging import get_logger
from app.rag.answer import AnswerResult, RagAnswerer
from app.rag.citation import Citation
from app.rag.indexer import Indexer
from app.rag.retriever import RetrievalFilter
from app.schemas.kb import (
    CitationOut,
    DocumentAccepted,
    DocumentDeleted,
    IngestState,
    IngestStatus,
    KbAnswerResponse,
    KbQueryRequest,
)
from app.workers.celery_app import INGEST_QUEUE, celery_app, resolve_offpeak_eta
from app.workers.status import TaskStatusStore

router = APIRouter(prefix="/v1/kb", tags=["kb"])
logger = get_logger(__name__)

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

    副作用：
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


def _get_answerer(request: Request) -> RagAnswerer:
    """从 app.state 取知识库问答器。

    参数：
        request: 当前请求；从 app.state.rag_answerer 取。

    返回：
        RagAnswerer 实例。

    异常：
        ServiceDegradedError: 应用没有初始化问答器（生命周期未执行或测试未注入）。

    副作用：
        无网络 IO；不在请求里创建模型客户端。
    """

    answerer = getattr(request.app.state, "rag_answerer", None)
    if answerer is None:
        raise ServiceDegradedError("知识库问答服务未初始化")
    return cast(RagAnswerer, answerer)


def _get_indexer(request: Request) -> Indexer:
    """从 app.state 取索引器（删除文档用）。

    参数：
        request: 当前请求；从 app.state.rag_indexer 取。

    返回：
        Indexer 实例。

    异常：
        ServiceDegradedError: 应用没有初始化索引器。

    副作用：
        无网络 IO；构造 Indexer 时不连接 Qdrant。
    """

    indexer = getattr(request.app.state, "rag_indexer", None)
    if indexer is None:
        raise ServiceDegradedError("知识库索引器未初始化")
    return cast(Indexer, indexer)


def _citation_out(citation: Citation) -> CitationOut:
    """把领域层 Citation 转成接口模型。

    参数：
        citation: app.rag.citation.Citation。

    返回：
        CitationOut；heading_path 由元组转成列表以匹配 JSON 数组。

    副作用：
        纯转换，不做业务判断。
    """

    return CitationOut(
        index=citation.index,
        doc_id=citation.doc_id,
        title=citation.title,
        source=citation.source,
        version=citation.version,
        page=citation.page,
        heading_path=list(citation.heading_path),
        chunk_hash=citation.chunk_hash,
        text=citation.text,
    )


def _to_answer_response(result: AnswerResult) -> KbAnswerResponse:
    """把领域层 AnswerResult 转成接口响应模型。

    参数：
        result: RagAnswerer.answer 的返回值。

    返回：
        KbAnswerResponse；failure 枚举转为字符串值，citations 转为列表。

    副作用：
        纯转换，不做业务判断。
    """

    return KbAnswerResponse(
        answer=result.answer,
        refused=result.refused,
        failure=result.failure.value if result.failure is not None else None,
        coverage=result.coverage,
        citations=[_citation_out(item) for item in result.citations],
    )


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

    副作用：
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


# @router.post：FastAPI 装饰器，注册 POST /v1/kb/query；
# 执行时机：收到 JSON 问答请求、通过鉴权依赖后。
@router.post(
    "/query",
    response_model=KbAnswerResponse,
    summary="基于知识库回答并返回引用",
)
async def query_knowledge_base(
    payload: KbQueryRequest,
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
) -> KbAnswerResponse:
    """检索知识库并生成带引用的回答。

    参数：
        payload: 问题与可选 doc_ids 过滤。
        request: 当前请求；从 app.state 取问答器。
        user_id: Bearer JWT 的 sub，作为 owner_id 做权限过滤，不能由客户端覆盖。

    返回：
        KbAnswerResponse：answer / refused / failure / coverage / citations。

    异常：
        InvalidArgumentError: 问题为空白，或 doc_ids 含空白项。
        ServiceDegradedError: 问答器未初始化，或检索异常（已转统一 503）。
        AppError: 模型调用失败等业务异常原样上抛，由全局处理器转统一响应。

    副作用：
        读 Qdrant、本地编码与重排、调用模型；不写库。
    """

    question = payload.question.strip()
    if not question:
        raise InvalidArgumentError("question 不能为空")
    filters: RetrievalFilter | None = None
    if payload.doc_ids is not None:
        cleaned_ids = tuple(item.strip() for item in payload.doc_ids)
        if any(not item for item in cleaned_ids):
            raise InvalidArgumentError("doc_ids 不能包含空白项")
        try:
            filters = RetrievalFilter(doc_ids=cleaned_ids)
        except ValueError as exc:
            # 过滤参数的 ValueError 收敛为 400，不能变成 500 内部错误
            raise InvalidArgumentError(str(exc)) from exc

    answerer = _get_answerer(request)
    try:
        result = await answerer.answer(question, owner_id=user_id, filters=filters)
    except AppError:
        raise
    except Exception as exc:
        # 向量库/本地模型等非业务异常统一转 503，内部堆栈只进日志
        raise ServiceDegradedError("知识库问答服务暂不可用，请稍后重试") from exc
    return _to_answer_response(result)


# @router.delete：FastAPI 装饰器，注册 DELETE /v1/kb/documents/{doc_id}；
# 执行时机：调用删除接口并通过鉴权依赖后（删除权限校验 6.2 补齐）。
@router.delete(
    "/documents/{doc_id}",
    response_model=DocumentDeleted,
    summary="删除文档并级联删除向量",
)
async def delete_document(
    doc_id: str,
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
) -> DocumentDeleted:
    """按 doc_id 删除该文档在 Qdrant 中的全部向量块。

    参数：
        doc_id: 业务文档 ID，不能为空白。
        request: 当前请求；从 app.state 取索引器。
        user_id: Bearer JWT 的 sub（依赖注入，本步只保证必须登录）。

    返回：
        DocumentDeleted：doc_id 与实际删除块数；文档不存在时块数为 0，仍返回 200。

    异常：
        InvalidArgumentError: doc_id 为空白。
        ServiceDegradedError: 索引器未初始化，或向量库异常（已转统一 503）。
        Unauthenticated: 缺少或无效的 Bearer token（依赖中抛出）。

    副作用：
        从 Qdrant 集合删除该文档全部点；不影响其他文档。
    """

    cleaned = doc_id.strip()
    if not cleaned:
        raise InvalidArgumentError("doc_id 不能为空")
    indexer = _get_indexer(request)
    try:
        deleted = await indexer.delete_document(cleaned)
    except ValueError as exc:
        raise InvalidArgumentError(str(exc)) from exc
    except Exception as exc:
        # Qdrant 失败统一转 503：用户只看到可重试提示，堆栈只进日志
        raise ServiceDegradedError("向量库暂不可用，请稍后重试") from exc
    logger.info("kb_document_deleted", doc_id=cleaned, deleted_chunks=deleted, user_id=user_id)
    return DocumentDeleted(doc_id=cleaned, deleted_chunks=deleted)
