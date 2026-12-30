# 文件：app/rag/embedder.py
"""本地向量化服务。

职责：
    封装 fastembed 的 BAAI/bge-small-zh-v1.5 模型：懒加载、预热、批量编码、
    查询编码，以及 CPU 推理的线程与并发控制。

边界：
    不读写 Qdrant、不做切分、不计算 chunk_hash；
    文档（passage）与查询（query）必须走不同方法，前缀由 fastembed 负责。

依赖：
    fastembed（ONNX Runtime，本地 CPU）；标准库 asyncio。
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

from fastembed import TextEmbedding

from app.core.config import get_settings

# 路线锁定的模型：512 维、中文、MIT；换模型必须同步改 Qdrant 集合维度。
EMBEDDING_MODEL_NAME: Final[str] = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIMENSION: Final[int] = 512
# 一批送入 ONNX 的条数；32 是内存占用与吞吐的折中，也是总纲要求的值。
EMBEDDING_BATCH_SIZE: Final[int] = 32
# 同时进行的 CPU 编码任务上限；避免多个线程把 CPU 打满、拖慢在线请求。
EMBEDDING_MAX_CONCURRENCY: Final[int] = 2
# 预热文本不参与入库，只触发模型与 ONNX 会话初始化。
_WARMUP_TEXT: Final[str] = "预热"


class Embedder(Protocol):
    """索引器依赖的最小向量化接口，测试可替换为假实现。"""

    @property
    def dimension(self) -> int:
        """向量维度。"""
        ...

    async def warmup(self) -> None:
        """加载模型并完成预热。"""
        ...

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """编码文档片段。"""
        ...

    async def embed_query(self, query: str) -> list[float]:
        """编码查询。"""
        ...


class FastEmbedder:
    """fastembed 的异步封装。

    模型在第一次使用时加载；加载与推理都通过 asyncio.to_thread 放到线程池，
    不阻塞事件循环。模型与维度按总纲锁定，不在构造参数里开放更换。
    """

    def __init__(
        self,
        *,
        batch_size: int = EMBEDDING_BATCH_SIZE,
        max_concurrency: int = EMBEDDING_MAX_CONCURRENCY,
    ) -> None:
        """创建编码器。

        参数：
            batch_size: 单批送入 ONNX 的条数，必须大于 0。
            max_concurrency: 同时进行的编码任务上限，必须大于 0。

        返回：
            无。

        异常：
            ValueError: batch_size 或 max_concurrency 小于等于 0 时抛出。

        副作用：
            构造时不加载模型、不访问网络；首次 warmup / 编码时才加载模型。
        """

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency 必须大于 0")
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._load_lock = asyncio.Lock()
        self._model: TextEmbedding | None = None

        settings = get_settings()
        p = Path(settings.fastembed_cache_path).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        self._cache_dir = str(p.resolve())

    @property
    def dimension(self) -> int:
        """返回向量维度。

        返回：
            EMBEDDING_DIMENSION（512）；Qdrant 集合维度必须与它一致。
        """

        return EMBEDDING_DIMENSION

    async def warmup(self) -> None:
        """加载模型并做一次预热编码。

        返回：
            无。

        副作用：
            首次调用会加载/下载模型；编码结果被丢弃，不写入 Qdrant。
            重复调用安全，但每次都会实际跑一次推理。
        """

        await self.embed_passages([_WARMUP_TEXT])

    async def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        """异步编码文档片段（passage）。

        参数：
            texts: 文档片段文本序列；允许为空。

        返回：
            与输入顺序一一对应的向量列表；输入为空时返回空列表。

        异常：
            RuntimeError: 模型返回的向量数量或维度不符合预期时抛出。

        副作用：
            首次调用加载模型；CPU 推理在线程池执行，semaphore 限制同时推理数。
        """

        if not texts:
            return []
        model = await self._ensure_model()
        text_list = list(texts)
        async with self._semaphore:
            vectors = await asyncio.to_thread(self._embed_passages_sync, model, text_list)
        self._validate_vectors(vectors, expected_count=len(text_list))
        return vectors

    async def embed_query(self, query: str) -> list[float]:
        """异步编码一条查询（query）。

        参数：
            query: 用户查询文本，不能为空白字符串。

        返回：
            512 维查询向量。

        异常：
            ValueError: query 为空白时抛出。
            RuntimeError: 模型返回的向量数量或维度不符合预期时抛出。

        副作用：
            首次调用加载模型；CPU 推理在线程池执行。
        """

        if not query.strip():
            raise ValueError("query 不能为空")
        model = await self._ensure_model()
        async with self._semaphore:
            vectors = await asyncio.to_thread(self._embed_query_sync, model, query)
        self._validate_vectors(vectors, expected_count=1)
        return vectors[0]

    async def _ensure_model(self) -> TextEmbedding:
        """惰性加载 fastembed 模型，并保证并发调用只加载一次。

        返回：
            已加载的 TextEmbedding 实例。

        异常：
            模型加载或下载失败时，异常原样向上抛出，由上层任务失败处理。

        副作用：
            首次调用可能下载模型文件到 fastembed 缓存目录。
        """

        if self._model is not None:
            return self._model

        async with self._load_lock:
            if self._model is None:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
                self._model = await asyncio.to_thread(
                    TextEmbedding,
                    model_name=EMBEDDING_MODEL_NAME,
                    cache_dir=self._cache_dir,  # 必须是你下载模型的那个绝对路径
                    local_files_only=True,  # 关键：禁止任何联网
                )
        return self._model

    def _embed_passages_sync(self, model: TextEmbedding, texts: list[str]) -> list[list[float]]:
        """在线程里同步执行 passage_embed 文档入库。

        参数：
            model: 已加载的模型。
            texts: 文档片段列表，非空。

        返回：
            向量列表，每条与输入一一对应。

        副作用：
            无（模型内部可能维护 ONNX 会话状态）。
        """

        return [
            [float(value) for value in vector]
            for vector in model.passage_embed(texts, batch_size=self._batch_size)
        ]

    def _embed_query_sync(self, model: TextEmbedding, query: str) -> list[list[float]]:
        """在线程里同步执行 query_embed 检索查询。

        参数：
            model: 已加载的模型。
            query: 单条查询文本，非空。

        返回：
            只包含一个向量的列表，方便复用数量校验。
        """

        return [
            [float(value) for value in vector]
            for vector in model.query_embed([query], batch_size=self._batch_size)
        ]

    def _validate_vectors(self, vectors: list[list[float]], *, expected_count: int) -> None:
        """校验编码器返回的数量与维度，尽早暴露模型/依赖异常。

        参数：
            vectors: 模型返回的向量列表。
            expected_count: 期望的向量条数，必须大于 0。

        返回：
            无。

        异常：
            RuntimeError: 数量或任一向量维度与期望不一致时抛出。
        """

        if len(vectors) != expected_count:
            raise RuntimeError(f"编码器返回 {len(vectors)} 个向量，期望 {expected_count} 个")
        for vector in vectors:
            if len(vector) != self.dimension:
                raise RuntimeError(f"编码器返回 {len(vector)} 维向量，期望 {self.dimension} 维")
