# 文件：app/rag/indexer.py
"""幂等向量入库。

职责：
    把 ParsedDocument 切分、本地编码并写入 Qdrant：
    用 chunk_hash 做内容寻址，同一文档重复导入不重复写；
    文档更新时只编码并写入变化块，删除失效旧块，元数据变化只更新 payload；
    写入 owner_id / updated_at 两个 payload 字段，供 2.4 检索做权限与时间过滤；
    支持按 doc_id 级联删除该文档在 Qdrant 中的全部向量（项目 B 删除文档）。

边界：
    不负责下载/加载文档（2.1）、不提供检索接口（2.4）、不写业务数据库；
    只记录调用方给的 owner_id，不做权限判定；不做“谁能删”的判断；连接与集合名由调用方注入。

依赖：
    qdrant-client；app.rag.embedder / splitter / models。
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Final

from qdrant_client import AsyncQdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.rag.embedder import Embedder
from app.rag.models import ParsedDocument
from app.rag.splitter import Chunk, split_document

DEFAULT_COLLECTION_NAME: Final[str] = "rag_chunks"
# 所有权为 public 的文档对所有已登录用户可见；也是 2.3 上传任务未传 owner 时的默认值。
PUBLIC_OWNER_ID: Final[str] = "public"
# 更新文档时按 doc_id 过滤；source 供按文件过滤，owner_id 供 2.4 权限过滤。
_PAYLOAD_KEYWORD_FIELDS: Final[tuple[str, ...]] = ("doc_id", "source", "owner_id")
# updated_at 是 Unix 秒，供 2.4 做时间范围过滤。
_PAYLOAD_INTEGER_FIELDS: Final[tuple[str, ...]] = ("updated_at",)
# scroll 每页条数；限制单次响应大小，同时按 next_page_offset 翻页取全量。
_SCROLL_PAGE_SIZE: Final[int] = 256
# upsert 每批点数；限制单次请求体大小。
_UPSERT_BATCH_SIZE: Final[int] = 64

# Qdrant 多进程并发建集合时，元数据已可见但 shard 未就绪会短暂返回 500；
# 仅对这种瞬态错误做有界退避重试，避免 worker 启动时直接失败。
_READY_MAX_ATTEMPTS: Final[int] = 8
_READY_BASE_DELAY_S: Final[float] = 0.1
_READY_MAX_DELAY_S: Final[float] = 1.0


@dataclass(frozen=True, slots=True)
class IndexResult:
    """一次入库的结果统计。

    Attributes:
        doc_id: 文档 ID。
        total_chunks: 新版本切分出的块总数。
        embedded_chunks: 本次实际送去编码的块数（仅新点）。
        upserted_chunks: 本次写入/覆盖的点数。
        payload_updated_chunks: 内容未变、仅 payload 更新的块数。
        deleted_chunks: 删除的旧版本失效块数。
        unchanged_chunks: 点与 payload 都未变化的块数。
        embed_seconds: 本次编码耗时（秒）；没有新块时为 0。
    """

    doc_id: str
    total_chunks: int
    embedded_chunks: int
    upserted_chunks: int
    payload_updated_chunks: int
    deleted_chunks: int
    unchanged_chunks: int
    embed_seconds: float


class Indexer:
    """将 ParsedDocument 幂等写入 Qdrant 的索引器。"""

    def __init__(
        self,
        client: AsyncQdrantClient,
        embedder: Embedder,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        """创建索引器。

        参数：
            client: 异步 Qdrant 客户端；测试可传 AsyncQdrantClient(":memory:")。
            embedder: 向量化实现；测试可传实现 Embedder 协议的假对象。
            collection_name: 集合名，不能为空；默认 rag_chunks。

        返回：
            无。

        异常：
            ValueError: collection_name 为空白时抛出。

        副作用：
            构造时不做网络 IO、不创建集合；首次 ensure_collection / index_document
            时才确保集合存在。
        """

        if not collection_name.strip():
            raise ValueError("collection_name 不能为空")
        self._client = client
        self._embedder = embedder
        self._collection_name = collection_name
        self._collection_ready = False
        self._ensure_lock = asyncio.Lock()

    async def ensure_collection(self) -> None:
        """确保集合与 payload 索引存在，并校验向量维度。

        返回：
            无。

        异常：
            ValueError: 已存在集合的向量维度与当前编码器不一致时抛出。
            Exception: Qdrant 创建集合或索引失败时原样上抛。

        副作用：
            首次成功调用会创建 collection 与 payload 索引；成功后缓存就绪状态。
            集合维度建库后不可修改，因此维度不一致必须尽早失败。
        """

        if self._collection_ready:
            return
        async with self._ensure_lock:
            if self._collection_ready:
                return
            if not await self._client.collection_exists(self._collection_name):
                try:
                    await self._client.create_collection(
                        collection_name=self._collection_name,
                        vectors_config=models.VectorParams(
                            size=self._embedder.dimension,
                            distance=models.Distance.COSINE,
                        ),
                    )
                except Exception:
                    # 多个 worker 可能同时判断“不存在”；另一个先建成功时继续，
                    # 只有确实仍不存在才把原异常抛出
                    if not await self._client.collection_exists(self._collection_name):
                        raise
            # info = await self._client.get_collection(self._collection_name)
            # 改用带重试的集合读取，等待 shard 就绪
            info = await self._get_collection_with_retry()
            vectors = info.config.params.vectors
            if (
                isinstance(vectors, models.VectorParams)
                and vectors.size != self._embedder.dimension
            ):
                raise ValueError(
                    f"Qdrant 集合 {self._collection_name} 的向量维度为 {vectors.size}，"
                    f"与编码器维度 {self._embedder.dimension} 不一致；建库后维度不可修改"
                )
            existing_fields = set(info.payload_schema or {})
            # 同时为关键字与整数过滤字段建索引
            index_fields: list[tuple[str, models.PayloadSchemaType]] = [
                (name, models.PayloadSchemaType.KEYWORD) for name in _PAYLOAD_KEYWORD_FIELDS
            ] + [(name, models.PayloadSchemaType.INTEGER) for name in _PAYLOAD_INTEGER_FIELDS]
            for field_name, field_schema in index_fields:
                if field_name in existing_fields:
                    continue
                try:
                    await self._client.create_payload_index(
                        collection_name=self._collection_name,
                        field_name=field_name,
                        field_schema=field_schema,
                        wait=True,
                    )
                except Exception:
                    # 多个 worker 同时建索引时，另一个成功即可；重新读取 schema 判断
                    # refreshed = await self._client.get_collection(self._collection_name)
                    # 建索引竞态后的重读也走重试辅助方法
                    refreshed = await self._get_collection_with_retry()
                    if field_name not in (refreshed.payload_schema or {}):
                        raise
            self._collection_ready = True

    # 增加集合读取重试辅助方法
    async def _get_collection_with_retry(self) -> models.CollectionInfo:
        """读取集合信息；对 Qdrant 创建竞态的 500 做有界退避重试。

        返回：
            Qdrant 的 CollectionInfo。

        异常：
            UnexpectedResponse: 重试耗尽或遇到非瞬态错误时原样抛出。

        副作用：
            等待新集合的 shard 完成初始化；仅重试包含
            "0 of 0 read operations failed" 的 500，不掩盖真实故障。
        """

        for attempt in range(_READY_MAX_ATTEMPTS):
            try:
                return await self._client.get_collection(self._collection_name)
            except UnexpectedResponse as exc:
                content = exc.content or b""
                is_initializing = (
                    exc.status_code == 500 and b"0 of 0 read operations failed" in content
                )
                if not is_initializing or attempt == _READY_MAX_ATTEMPTS - 1:
                    raise
                delay = min(
                    _READY_BASE_DELAY_S * (2**attempt),
                    _READY_MAX_DELAY_S,
                )
                await asyncio.sleep(delay)
        raise RuntimeError("重试循环意外结束：既未返回也未抛出异常")

    async def index_document(
        self,
        document: ParsedDocument,
        *,
        owner_id: str = PUBLIC_OWNER_ID,
        updated_at: int | None = None,
    ) -> IndexResult:
        """把一份解析结果幂等写入 Qdrant。

        参数：
            document: 步骤 2.1 解析出的文档；使用 meta 与 blocks。
            owner_id: 文档所有者；默认 "public" 表示公开文档；不能为空白。
            updated_at: 版本更新时间（Unix 秒）；None 表示不写，时间过滤不会命中。

        返回：
            IndexResult，记录本次新增、复用、删除与 payload 更新的块数。

        异常：
            ValueError: Qdrant 集合维度不匹配（由 ensure_collection 抛出）。
            RuntimeError: 编码器返回的向量数量与待编码块数不一致。
            Exception: Qdrant 或编码器失败时原样上抛，调用方任务可重试。

        副作用：
            - 按 chunk_hash 对应的确定性 UUID 写入点；
            - 删除该文档已不存在于新版本的旧块；
            - 元数据变化但内容未变时只更新 payload，不重新编码。

        幂等性：
            相同 document 重复调用不会新增或删除点，第二次 embedded/upserted 为 0。
            更新顺序为：先准备新向量，再删除失效旧点，最后写入新点。
        """

        if not owner_id.strip():
            raise ValueError("owner_id 不能为空")
        await self.ensure_collection()
        chunks = split_document(document)
        new_points = self._build_new_points(
            document, chunks, owner_id=owner_id, updated_at=updated_at
        )
        existing = await self._fetch_doc_points(document.meta.doc_id)
        existing_by_id = {str(point.id): point for point in existing}

        new_ids = {point_id for point_id, _, _ in new_points}
        old_ids = set(existing_by_id)
        stale_ids = old_ids - new_ids

        # 只有不存在的点才需要编码；内容寻址命中旧点的向量可以直接复用
        to_embed = [item for item in new_points if item[0] not in existing_by_id]
        # 内容没变但 payload 变了（标题、版本、页码、chunk_index 等），只更新 payload
        payload_updates = [
            (point_id, payload)
            for point_id, _, payload in new_points
            if point_id in existing_by_id and existing_by_id[point_id].payload != payload
        ]
        unchanged_chunks = len(new_points) - len(to_embed) - len(payload_updates)

        embed_seconds = 0.0
        vectors: list[list[float]] = []
        if to_embed:
            texts = [chunk.text for _, chunk, _ in to_embed]
            started = time.perf_counter()  # 高精度的性能分析和时间测量
            vectors = await self._embedder.embed_passages(texts)
            embed_seconds = time.perf_counter() - started
            if len(vectors) != len(to_embed):
                raise RuntimeError(f"编码器返回 {len(vectors)} 个向量，期望 {len(to_embed)} 个")

        # 先删失效旧点，再写新点；先编码再删除，避免编码失败时整篇文档已消失
        if stale_ids:
            # Qdrant 模型字段是 list[ExtendedPointId]（int | str），用 list[Any]
            # 避免 list[str] 因泛型不变性导致的 mypy 误报
            stale_point_ids: list[Any] = list(stale_ids)
            await self._client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=stale_point_ids),
                wait=True,
            )

        points = [
            models.PointStruct(id=point_id, vector=vector, payload=payload)
            for (point_id, _, payload), vector in zip(to_embed, vectors, strict=True)
        ]
        for start in range(0, len(points), _UPSERT_BATCH_SIZE):
            await self._client.upsert(
                collection_name=self._collection_name,
                points=points[start : start + _UPSERT_BATCH_SIZE],
                wait=True,
            )

        for point_id, payload in payload_updates:
            payload_point_ids: list[Any] = [point_id]
            await self._client.set_payload(
                collection_name=self._collection_name,
                payload=payload,
                points=payload_point_ids,
                wait=True,
            )

        return IndexResult(
            doc_id=document.meta.doc_id,
            total_chunks=len(new_points),
            embedded_chunks=len(to_embed),
            upserted_chunks=len(points),
            payload_updated_chunks=len(payload_updates),
            deleted_chunks=len(stale_ids),
            unchanged_chunks=unchanged_chunks,
            embed_seconds=embed_seconds,
        )

    async def delete_document(self, doc_id: str) -> int:
        """按 doc_id 删除该文档在 Qdrant 中的全部点（级联删向量）。

        参数：
            doc_id: 业务文档 ID，不能为空白。

        返回：
            实际删除的点数；文档不存在或集合不存在时返回 0。

        异常：
            ValueError: doc_id 为空白时抛出。
            Exception: Qdrant 读取或删除失败时原样上抛，调用方可重试。

        幂等性：
            重复调用安全：第二次返回 0，不报错。

        副作用：
            分页读取该文档全部点 ID，再按点 ID 一次删除（wait=True）。
        """

        cleaned = doc_id.strip()
        if not cleaned:
            raise ValueError("doc_id 不能为空")
        # 集合不存在说明从未入库：直接返回 0，不能为了删除反而新建空集合
        if not await self._client.collection_exists(self._collection_name):
            return 0
        records = await self._fetch_doc_points(cleaned)
        if not records:
            return 0
        # 先取全量点 ID 再一次删除：返回删除条数供接口响应与日志，重复调用幂等
        point_ids: list[Any] = [str(record.id) for record in records]
        await self._client.delete(
            collection_name=self._collection_name,
            points_selector=models.PointIdsList(points=point_ids),
            wait=True,
        )
        return len(point_ids)

    def _build_new_points(
        self,
        document: ParsedDocument,
        chunks: list[Chunk],
        *,
        owner_id: str,
        updated_at: int | None = None,
    ) -> list[tuple[str, Chunk, dict[str, Any]]]:
        """为每个 chunk 生成确定性点 ID 与 payload。

        参数：
            document: 解析结果，提供 doc_id 与元数据。
            chunks: 切分后的块，顺序即 chunk_index。
            owner_id: 文档所有者，原样写入 payload；不做权限判定。
            updated_at: 更新时间（Unix 秒）；None 时不写该字段。

        返回：
            (点 ID, chunk, payload) 三元组列表；点 ID 是 UUID 字符串。

        规则：
            ID = uuid5(NAMESPACE_URL, f"agent-lab/rag/{doc_id}/{chunk_hash}/{occurrence}")；
            occurrence 区分同一文档内内容完全相同的 chunk，保证相同输入得到相同 ID。
        """

        doc_id = document.meta.doc_id
        occurrences: dict[str, int] = {}
        result: list[tuple[str, Chunk, dict[str, Any]]] = []
        for chunk in chunks:
            occurrence = occurrences.get(chunk.chunk_hash, 0)
            occurrences[chunk.chunk_hash] = occurrence + 1
            point_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"agent-lab/rag/{doc_id}/{chunk.chunk_hash}/{occurrence}",
                )
            )
            payload: dict[str, Any] = {
                "doc_id": doc_id,
                "owner_id": owner_id,
                "title": document.meta.title,
                "source": document.meta.source,
                "version": document.meta.version,
                "page": chunk.page,
                "heading_path": list(chunk.heading_path),
                "chunk_index": chunk.chunk_index,
                "chunk_hash": chunk.chunk_hash,
                "text": chunk.text,
            }
            # updated_at 只在调用方给出时写入：保持历史调用 payload 不变、重复导入仍幂等
            if updated_at is not None:
                # 统一存整数秒，避免浮点时间戳让范围查询边界不好解释
                payload["updated_at"] = int(updated_at)
            result.append((point_id, chunk, payload))
        return result

    async def _fetch_doc_points(self, doc_id: str) -> list[models.Record]:
        """按 doc_id 读取该文档在 Qdrant 中的全部点（不含向量）。

        参数：
            doc_id: 业务文档 ID。

        返回：
            所有匹配点的列表；没有时返回空列表。

        副作用：
            只读 Qdrant；按 next_page_offset 翻页，避免大文档只读到第一页。
        """

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="doc_id",
                    match=models.MatchValue(value=doc_id),
                )
            ]
        )
        records: list[models.Record] = []
        offset: Any = None
        while True:
            page, next_offset = await self._client.scroll(
                collection_name=self._collection_name,
                scroll_filter=scroll_filter,
                limit=_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            records.extend(page)
            if next_offset is None:
                break
            offset = next_offset
        return records
