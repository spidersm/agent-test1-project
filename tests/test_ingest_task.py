# 文件：tests/test_ingest_task.py
"""步骤 2.3 异步摄取任务的单元/集成测试。

覆盖：
    1. Celery 序列化、acks_late、prefetch、超时、visibility_timeout；
    2. 北京时间优惠时段与错峰 ETA；
    3. Redis 状态机与死信；
    4. 异步核心任务的解析/编码/入库与重试幂等。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import fakeredis.aioredis
import pytest
from qdrant_client import AsyncQdrantClient

from app.core.config import get_settings
from app.rag.embedder import EMBEDDING_DIMENSION
from app.rag.indexer import Indexer
from app.schemas.kb import IngestState
from app.workers.celery_app import (
    INGEST_QUEUE,
    celery_app,
    next_offpeak_start,
    resolve_offpeak_eta,
)
from app.workers.ingest import _retry_delay, ingest_document_core
from app.workers.status import TaskStatusStore, dead_letter_key, status_key

_SAMPLE_MD = Path(__file__).resolve().parent / "fixtures" / "rag" / "sample.md"


def _vector(text: str) -> list[float]:
    """生成固定 512 维的确定性假向量。

    参数：
        text: 任意文本。

    返回：
        512 维浮点列表。
    """

    seed = sum(ord(char) for char in text) % 997
    return [float((seed + index) % 997) / 997.0 for index in range(EMBEDDING_DIMENSION)]


class _FakeEmbedder:
    """最小假编码器，避免测试加载真实 fastembed 模型。"""

    @property
    def dimension(self) -> int:
        """返回路线锁定的向量维度。"""

        return EMBEDDING_DIMENSION

    async def warmup(self) -> None:
        """假实现无需预热。"""

        return None

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """返回与输入一一对应的假向量。"""

        return [_vector(text) for text in texts]

    async def embed_query(self, query: str) -> list[float]:
        """返回假查询向量。"""

        return _vector(query)


def test_celery_config_uses_json_and_acks_late() -> None:
    """Celery 必须只接受 JSON、延迟 ack，并给长任务设置足够 visibility_timeout。"""

    settings = get_settings()
    conf = celery_app.conf
    assert conf.task_serializer == "json"
    assert "json" in conf.accept_content
    assert conf.task_default_queue == INGEST_QUEUE
    assert conf.task_acks_late is True
    assert conf.task_reject_on_worker_lost is True
    assert conf.worker_prefetch_multiplier == 1
    assert conf.task_soft_time_limit == settings.ingest_soft_time_limit_s
    assert conf.task_time_limit == settings.ingest_time_limit_s
    assert conf.worker_concurrency == settings.ingest_worker_concurrency
    assert conf.broker_transport_options["visibility_timeout"] > settings.ingest_time_limit_s


def test_offpeak_eta_windows() -> None:
    """优惠时段内立即执行；窗口外排到下一个 00:30，08:30 算窗口外。"""

    tz = ZoneInfo("Asia/Shanghai")
    before = datetime(2026, 1, 2, 0, 29, tzinfo=tz)
    inside = datetime(2026, 1, 2, 1, 0, tzinfo=tz)
    at_end = datetime(2026, 1, 2, 8, 30, tzinfo=tz)
    late = datetime(2026, 1, 2, 23, 0, tzinfo=tz)

    assert resolve_offpeak_eta(offpeak=True, now=inside) is None
    assert resolve_offpeak_eta(offpeak=False, now=late) is None

    eta_before = resolve_offpeak_eta(offpeak=True, now=before)
    assert eta_before is not None
    assert eta_before.replace(tzinfo=None) == datetime(2026, 1, 2, 0, 30)

    eta_end = resolve_offpeak_eta(offpeak=True, now=at_end)
    assert eta_end is not None
    assert eta_end.replace(tzinfo=None) == datetime(2026, 1, 3, 0, 30)

    eta_late = resolve_offpeak_eta(offpeak=True, now=late)
    assert eta_late is not None
    assert eta_late.replace(tzinfo=None) == datetime(2026, 1, 3, 0, 30)


def test_offpeak_rejects_naive_datetime() -> None:
    """缺少时区的时间无法判断北京时间，必须显式失败。"""

    with pytest.raises(ValueError):
        next_offpeak_start(datetime(2026, 1, 2, 0, 29))


def test_retry_delay_grows_and_caps() -> None:
    """重试退避按 2 的幂增长，并封顶 300 秒。"""

    settings = get_settings().model_copy(update={"ingest_retry_backoff_s": 10.0})

    assert _retry_delay(0, settings) == 10.0
    assert _retry_delay(1, settings) == 20.0
    assert _retry_delay(10, settings) == 300.0


async def test_status_store_transitions_and_ttl() -> None:
    """状态写入后可读出、带 TTL，并能写入 failed。"""

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = TaskStatusStore(redis, ttl_s=60)

    await store.create_pending("task-1", "doc-1")
    pending = await store.get("task-1")
    assert pending is not None
    assert pending.state is IngestState.PENDING

    await store.set_stage("task-1", "doc-1", IngestState.PARSING, message="解析中", retries=1)
    parsing = await store.get("task-1")
    assert parsing is not None
    assert parsing.state is IngestState.PARSING
    assert parsing.retries == 1

    ttl = await redis.ttl(status_key("task-1"))
    assert 0 < ttl <= 60

    await store.mark_failed("task-1", "doc-1", message="失败", retries=2, error="坏文件")
    failed = await store.get("task-1")
    assert failed is not None
    assert failed.state is IngestState.FAILED
    assert failed.error == "坏文件"
    assert await store.get("missing-task") is None


async def test_dead_letter_record_is_written() -> None:
    """最终失败要写入死信列表，供人工排查与告警。"""

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = TaskStatusStore(redis, ttl_s=60)

    await store.add_dead_letter(
        task_id="task-2",
        doc_id="doc-2",
        retries=3,
        error="ValueError: boom",
    )
    raw = await redis.lindex(dead_letter_key(), 0)
    assert raw is not None
    record = json.loads(raw)
    assert record["task_id"] == "task-2"
    assert record["doc_id"] == "doc-2"
    assert record["retries"] == 3


async def test_ingest_core_updates_status_and_indexes() -> None:
    """核心流程：解析样本、编码、写 Qdrant，并把状态推进到 done。"""

    qdrant = AsyncQdrantClient(":memory:")
    indexer = Indexer(qdrant, _FakeEmbedder(), collection_name="test_ingest")
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = TaskStatusStore(redis, ttl_s=60)
    task_id = "task-core-1"
    doc_id = "doc-core-1"
    await store.create_pending(task_id, doc_id)

    result = await ingest_document_core(
        task_id=task_id,
        doc_id=doc_id,
        source_path=_SAMPLE_MD,
        version="1",
        title=None,
        retries=0,
        indexer=indexer,
        status_store=store,
    )

    status = await store.get(task_id)
    assert status is not None
    assert status.state is IngestState.DONE
    assert result.total_chunks > 0
    assert result.embedded_chunks == result.total_chunks
    count = await qdrant.count(collection_name="test_ingest", exact=True)
    assert count.count == result.total_chunks
    await qdrant.close()


async def test_ingest_core_rerun_does_not_duplicate_chunks() -> None:
    """模拟任务重试：同一文档再跑一次核心流程，点数不变、第二次不重编码。"""

    qdrant = AsyncQdrantClient(":memory:")
    indexer = Indexer(qdrant, _FakeEmbedder(), collection_name="test_ingest")
    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    store = TaskStatusStore(redis, ttl_s=60)
    task_id = "task-core-2"
    doc_id = "doc-core-2"
    await store.create_pending(task_id, doc_id)

    first = await ingest_document_core(
        task_id=task_id,
        doc_id=doc_id,
        source_path=_SAMPLE_MD,
        version="1",
        title=None,
        retries=0,
        indexer=indexer,
        status_store=store,
    )
    second = await ingest_document_core(
        task_id=task_id,
        doc_id=doc_id,
        source_path=_SAMPLE_MD,
        version="1",
        title=None,
        retries=1,
        indexer=indexer,
        status_store=store,
    )

    count = await qdrant.count(collection_name="test_ingest", exact=True)
    assert second.embedded_chunks == 0
    assert second.total_chunks == first.total_chunks
    assert count.count == first.total_chunks
    await qdrant.close()
