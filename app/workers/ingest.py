# 文件：app/workers/ingest.py
"""知识库摄取任务。

职责：
    把上传到磁盘的文档解析、切分、编码并写入 Qdrant；
    在 Redis 中推进 pending -> parsing -> embedding -> done/failed 状态；
    临时失败自动重试，永久失败或重试耗尽写死信。

边界：
    不在 API 请求线程里执行解析/编码；不实现 HTTP 接口；
    不重新实现切分/编码/去重（复用 2.1/2.2）；
    不保证跨文档事务，依赖 2.2 Indexer 的幂等写入保证重试安全。

依赖：
    celery、app.rag.loader/indexer/embedder、app.infra、app.workers.status。
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from celery.signals import worker_process_init, worker_process_shutdown
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.infra.qdrant import create_qdrant
from app.infra.redis import create_redis
from app.rag.embedder import FastEmbedder
from app.rag.indexer import Indexer, IndexResult
from app.rag.loader import load_document
from app.rag.models import ParseError
from app.schemas.kb import IngestState
from app.workers.celery_app import celery_app
from app.workers.status import TaskStatusStore

logger = get_logger(__name__)
_settings = get_settings()

# 重试退避上限（秒）：防止指数增长到不可等待；超过上限后按上限重试。
_RETRY_MAX_BACKOFF_S: Final[float] = 300.0


@dataclass(slots=True)
class _WorkerRuntime:
    """Celery worker 子进程内复用的事件循环与异步客户端。"""

    settings: Settings
    loop: asyncio.AbstractEventLoop
    redis: Redis
    qdrant: AsyncQdrantClient
    embedder: FastEmbedder
    indexer: Indexer
    status: TaskStatusStore


_runtime: _WorkerRuntime | None = None


async def _build_runtime(settings: Settings, loop: asyncio.AbstractEventLoop) -> _WorkerRuntime:
    """创建 worker 进程内的长期资源并预热模型。

    参数：
        settings: 当前进程的配置。
        loop: 该资源所属的事件循环。

    返回：
        _WorkerRuntime；Redis/Qdrant 客户端已构造，模型已加载并预热。

    异常：
        Exception: Qdrant 不可用、集合维度不一致、模型加载失败时上抛，
            由 worker 启动失败或任务重试处理。

    副作用：
        连接 Qdrant/Redis（首次实际命令时）；创建 Qdrant 集合并预热模型。
    """

    redis = create_redis(settings)
    qdrant = create_qdrant(settings)
    embedder = FastEmbedder()
    indexer = Indexer(qdrant, embedder, collection_name=settings.rag_collection_name)
    # 先确认集合与维度，再花时间加载/预热模型；配置错时尽早失败
    await indexer.ensure_collection()
    await embedder.warmup()
    status = TaskStatusStore(redis, ttl_s=settings.kb_task_status_ttl_s)
    return _WorkerRuntime(
        settings=settings,
        loop=loop,
        redis=redis,
        qdrant=qdrant,
        embedder=embedder,
        indexer=indexer,
        status=status,
    )


def _ensure_runtime() -> _WorkerRuntime:
    """返回当前 worker 进程的运行时；首次调用时创建。

    返回：
        _WorkerRuntime。

    异常：
        Exception: 运行时初始化失败时上抛，不缓存半初始化状态。

    副作用：
        首次调用创建事件循环并加载模型；之后复用。

    并发：
        仅在 Celery prefork 子进程（单线程任务执行）内调用；不要在同进程多线程里并发调用。
    """

    global _runtime
    if _runtime is not None:
        return _runtime
    settings = _settings
    loop = asyncio.new_event_loop()
    try:
        runtime = loop.run_until_complete(_build_runtime(settings, loop))
    except BaseException:
        loop.close()
        raise
    _runtime = runtime
    return runtime


async def _close_runtime_async(runtime: _WorkerRuntime) -> None:
    """关闭运行时持有的异步客户端。

    参数：
        runtime: 要关闭的运行时。

    返回：
        无。

    副作用：
        关闭 Redis 与 Qdrant 客户端；不关闭事件循环（由调用方关闭）。
    """

    await runtime.redis.aclose()
    await runtime.qdrant.close()


def _close_runtime() -> None:
    """关闭当前 worker 进程的运行时与事件循环。

    返回：
        无。

    副作用：
        关闭异步客户端并关闭事件循环；重复调用是安全的。
    """

    global _runtime
    runtime = _runtime
    if runtime is None:
        return
    _runtime = None
    try:
        runtime.loop.run_until_complete(_close_runtime_async(runtime))
    finally:
        runtime.loop.close()


# @worker_process_init.connect：Celery 信号装饰器，在每个 prefork 子进程启动时执行；
# 目的是提前加载模型/Qdrant 集合，避免第一条任务承担冷启动。
@worker_process_init.connect
def _on_worker_process_init(**_: Any) -> None:
    """在 worker 子进程启动时初始化运行时。

    参数：
        **_: Celery 信号参数，本函数不使用。

    返回：
        无。

    副作用：
        配置结构化日志；创建事件循环、连接客户端并预热模型；
        失败时让子进程启动失败。
    """

    # worker 不经过 FastAPI 的 lifespan，日志管道要在子进程里独立初始化
    configure_logging(_settings)
    _ensure_runtime()


# @worker_process_shutdown.connect：Celery 信号装饰器，在 worker 子进程退出时执行；
# 目的是关闭异步客户端和事件循环，避免资源泄漏。
@worker_process_shutdown.connect
def _on_worker_process_shutdown(**_: Any) -> None:
    """在 worker 子进程退出时释放运行时。

    参数：
        **_: Celery 信号参数，本函数不使用。

    返回：
        无。

    副作用：
        关闭 Redis/Qdrant 客户端与事件循环。
    """

    _close_runtime()


async def ingest_document_core(
    *,
    task_id: str,
    doc_id: str,
    source_path: str | Path,
    version: str,
    title: str | None,
    retries: int,
    indexer: Indexer,
    status_store: TaskStatusStore,
) -> IndexResult:
    """执行解析、切分、编码与入库的异步核心流程。

    参数：
        task_id: Celery 任务 ID，用于状态 key。
        doc_id: 业务文档 ID，跨版本稳定。
        source_path: 上传文件路径。
        version: 文档版本号。
        title: 标题，可为 None（由解析器按文件名推断）。
        retries: 当前已发生的重试次数，写入状态。
        indexer: 2.2 的幂等索引器。
        status_store: 任务状态仓库。

    返回：
        IndexResult，包含本次入库统计。

    异常：
        ParseError: 文档解析失败（损坏、扫描件、加密、没有文本）等永久错误。
        ValueError: 参数/配置错误，例如集合维度不匹配。
        Exception: 编码或 Qdrant 的临时/未预期异常，由调用方决定是否重试。

    副作用：
        更新 Redis 状态；读取上传文件；写入 Qdrant。
    """

    await status_store.set_stage(
        task_id,
        doc_id,
        IngestState.PARSING,
        message="正在解析文档",
        retries=retries,
    )
    # 解析是同步 CPU/文件 IO，放到线程里跑，避免阻塞 worker 的事件循环
    parsed = await asyncio.to_thread(
        load_document,
        Path(source_path),
        doc_id=doc_id,
        version=version,
        title=title,
    )
    await status_store.set_stage(
        task_id,
        doc_id,
        IngestState.EMBEDDING,
        message="正在编码并写入 Qdrant",
        retries=retries,
    )
    result = await indexer.index_document(parsed)
    await status_store.set_stage(
        task_id,
        doc_id,
        IngestState.DONE,
        message=f"处理完成：共 {result.total_chunks} 块，本次编码 {result.embedded_chunks} 块",
        retries=retries,
    )
    return result


def _retry_delay(retries: int, settings: Settings) -> float:
    """计算第 retries 次重试前的等待秒数。

    参数：
        retries: 已经发生的重试次数，从 0 开始。
        settings: 应用配置，提供重试退避起点。

    返回：
        min(base * 2^retries, 300) 秒。
    """

    base: float = float(settings.ingest_retry_backoff_s)
    delay: float = base * (2**retries)
    return min(delay, _RETRY_MAX_BACKOFF_S)


def _public_error(exc: Exception) -> str:
    """把异常转成可展示给用户的安全短文本。

    参数：
        exc: 捕获到的异常。

    返回：
        ParseError 的业务说明（如“扫描件不支持 OCR”）；
        其他异常返回通用文案，避免泄露内部细节。
    """

    if isinstance(exc, ParseError):
        return str(exc)
    return "文档处理失败，请稍后重试"


async def _mark_pending_for_retry(
    status_store: TaskStatusStore,
    *,
    task_id: str,
    doc_id: str,
    next_retries: int,
) -> None:
    """把任务状态改回 pending，等待下一次重试。

    参数：
        status_store: 任务状态仓库。
        task_id: 任务 ID。
        doc_id: 文档 ID。
        next_retries: 下一次尝试对应的重试次数。

    返回：
        无。

    副作用：
        写入 Redis 状态；保留上传文件以便下一次尝试。
    """

    await status_store.set_stage(
        task_id,
        doc_id,
        IngestState.PENDING,
        message=f"处理失败，等待第 {next_retries} 次重试",
        retries=next_retries,
    )


async def _finalize_failure(
    status_store: TaskStatusStore,
    *,
    task_id: str,
    doc_id: str,
    retries: int,
    public_error: str,
    internal_error: str,
) -> None:
    """写终态 failed 并追加死信。

    参数：
        status_store: 任务状态仓库。
        task_id: 任务 ID。
        doc_id: 文档 ID。
        retries: 已发生的重试次数。
        public_error: 给用户看的安全短文本。
        internal_error: 给排障用的异常类型与消息，只进死信。

    返回：
        无。

    副作用：
        写入 Redis 状态并 LPUSH 死信列表。
    """

    await status_store.mark_failed(
        task_id,
        doc_id,
        message="文档处理失败",
        retries=retries,
        error=public_error,
    )
    await status_store.add_dead_letter(
        task_id=task_id,
        doc_id=doc_id,
        retries=retries,
        error=internal_error,
    )


def _cleanup_upload(source_path: str, *, task_id: str, settings: Settings) -> None:
    """删除任务完成/终结失败后的上传文件，只允许删除上传目录下的文件。

    参数：
        source_path: 上传文件路径。
        task_id: 任务 ID，用于日志。
        settings: 应用配置，提供上传根目录。

    返回：
        无。

    副作用：
        删除文件；如果父目录为空且不是上传根目录，也删除父目录。

    规则：
        路径不在 KB_UPLOAD_DIR 下时只记警告、不删除，避免误删任意文件。
    """

    upload_root = Path(settings.kb_upload_dir).expanduser().resolve()
    path = Path(source_path).expanduser().resolve()
    if not path.is_relative_to(upload_root):
        logger.warning("skip_unexpected_upload_cleanup", task_id=task_id)
        return
    try:
        path.unlink(missing_ok=True)
        if path.parent != upload_root:
            path.parent.rmdir()
    except OSError as exc:
        logger.warning(
            "upload_cleanup_failed",
            task_id=task_id,
            error_type=type(exc).__name__,
        )


# @celery_app.task：Celery 装饰器，把函数注册为任务；bind=True 让函数拿到任务实例 self，
# 从而读取 self.request.retries 并调用 self.retry；执行时机：worker 从 broker 取到任务时。
@celery_app.task(
    bind=True,
    name="kb.ingest_document",
    max_retries=_settings.ingest_max_retries,
)
def ingest_document(
    self: Any,
    *,
    source_path: str,
    doc_id: str,
    version: str,
    title: str | None = None,
) -> dict[str, Any]:
    """Celery 入口：执行一次文档摄取，失败时按策略重试。

    参数：
        self: Celery 注入的任务实例（bind=True）。
        source_path: 上传文件路径。
        doc_id: 业务文档 ID。
        version: 文档版本号。
        title: 标题，可为 None。

    返回：
        入库统计字典；含 total_chunks / embedded_chunks 等字段。

    异常：
        ParseError: 永久解析错误，立即标记 failed 并写死信。
        Exception: 临时错误在重试次数内抛 Retry；耗尽后写 failed/死信并上抛。

    副作用：
        读写 Redis 状态、读写文件、写 Qdrant；终结后删除上传文件。
    """

    task_id = str(self.request.id or uuid.uuid4())
    settings = _settings
    try:
        runtime = _ensure_runtime()
    except Exception as exc:
        # 运行时初始化失败时还没有状态仓库，只能交给 Celery 重试或失败
        if self.request.retries < settings.ingest_max_retries:
            # self.retry 来自 bind=True 传入的 Celery Task 实例，
            # 它抛 Retry 异常让 worker 按 countdown 重新投递、递增 request.retries；
            # 重试次数由装饰器的 max_retries 控制，耗尽后转为任务失败
            raise self.retry(
                exc=exc,
                countdown=_retry_delay(self.request.retries, settings),
            ) from exc
        raise

    try:
        result = runtime.loop.run_until_complete(
            ingest_document_core(
                task_id=task_id,
                doc_id=doc_id,
                source_path=source_path,
                version=version,
                title=title,
                retries=self.request.retries,
                indexer=runtime.indexer,
                status_store=runtime.status,
            )
        )
    except (ParseError, ValueError) as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        runtime.loop.run_until_complete(
            _finalize_failure(
                runtime.status,
                task_id=task_id,
                doc_id=doc_id,
                retries=self.request.retries,
                public_error=_public_error(exc),
                internal_error=error_text,
            )
        )
        _cleanup_upload(source_path, task_id=task_id, settings=settings)
        logger.warning(
            "ingest_failed_permanent",
            task_id=task_id,
            doc_id=doc_id,
            error_type=type(exc).__name__,
        )
        raise
    except Exception as exc:
        if self.request.retries < settings.ingest_max_retries:
            runtime.loop.run_until_complete(
                _mark_pending_for_retry(
                    runtime.status,
                    task_id=task_id,
                    doc_id=doc_id,
                    next_retries=self.request.retries + 1,
                )
            )
            logger.warning(
                "ingest_retry_scheduled",
                task_id=task_id,
                doc_id=doc_id,
                retries=self.request.retries + 1,
                error_type=type(exc).__name__,
            )
            raise self.retry(
                exc=exc,
                countdown=_retry_delay(self.request.retries, settings),
            ) from exc

        runtime.loop.run_until_complete(
            _finalize_failure(
                runtime.status,
                task_id=task_id,
                doc_id=doc_id,
                retries=self.request.retries,
                public_error=_public_error(exc),
                internal_error=f"{type(exc).__name__}: {exc}",
            )
        )
        _cleanup_upload(source_path, task_id=task_id, settings=settings)
        logger.exception(
            "ingest_failed",
            task_id=task_id,
            doc_id=doc_id,
            retries=self.request.retries,
        )
        raise

    _cleanup_upload(source_path, task_id=task_id, settings=settings)
    return {
        "task_id": task_id,
        "doc_id": result.doc_id,
        "total_chunks": result.total_chunks,
        "embedded_chunks": result.embedded_chunks,
        "upserted_chunks": result.upserted_chunks,
        "payload_updated_chunks": result.payload_updated_chunks,
        "deleted_chunks": result.deleted_chunks,
        "unchanged_chunks": result.unchanged_chunks,
        "embed_seconds": result.embed_seconds,
    }
