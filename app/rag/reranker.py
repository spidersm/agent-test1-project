"""本地交叉编码器重排。

职责：
    封装 fastembed 的 BAAI/bge-reranker-base：懒加载、预热、对“查询-候选片段”
    逐对打分，把原始 logit 转成 0–1 的相关概率并按分数取 Top-K。

边界：
    不负责向量召回（retriever 负责）、不按阈值丢弃结果（策略在 retriever）、
    不写 Qdrant、不调用任何外部接口。

依赖：
    fastembed（TextCrossEncoder）；标准库。
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder

from app.core.config import get_settings

# 路线锁定的重排模型：与向量模型同一个运行时，0 把外部 Key，数据不出内网。
RERANKER_MODEL_NAME: Final[str] = "BAAI/bge-reranker-base"
# 一次送入交叉编码器的查询-文档对数：每条都要过一遍模型，批太大内存涨得快。
RERANKER_BATCH_SIZE: Final[int] = 16
# 同时进行的重排任务上限：重排与线上查询抢 CPU，限成 1 个避免把事件循环线程池占满。
RERANKER_MAX_CONCURRENCY: Final[int] = 1
# 概率下限与上限：避免把 sigmoid 的 0/1 极端值直接拿去和阈值比较。
_MIN_PROBABILITY: Final[float] = 1e-6
# 预热用的固定查询与文档：只触发模型加载，结果丢弃，不参与业务。
_WARMUP_QUERY: Final[str] = "预热查询"
_WARMUP_DOCUMENT: Final[str] = "预热文档"


@dataclass(frozen=True, slots=True)
class RerankHit:
    """一条重排结果。

    Attributes:
        index: 对应输入 documents 的下标，调用方用它找回原文。
        score: sigmoid 后的相关概率，位于 (0, 1)，越大越相关。
    """

    index: int
    score: float


class Reranker(Protocol):
    """检索器依赖的最小重排接口，测试可替换为假实现。"""

    async def warmup(self) -> None:
        """加载模型并完成一次预热。"""
        ...

    async def rerank(self, query: str, documents: Sequence[str], *, top_k: int) -> list[RerankHit]:
        """给候选片段打分并返回按分数降序的 Top-K。"""
        ...


class FastReranker:
    """fastembed TextCrossEncoder 的异步封装。

    模型在第一次使用时加载；加载与推理都通过 asyncio.to_thread 放到线程池，
    不阻塞事件循环。模型按总纲锁定，不在构造参数里开放更换。
    """

    def __init__(
        self,
        *,
        batch_size: int = RERANKER_BATCH_SIZE,
        max_concurrency: int = RERANKER_MAX_CONCURRENCY,
    ) -> None:
        """创建重排器。

        参数：
            batch_size: 单批送入交叉编码器的对数，必须大于 0。
            max_concurrency: 同时进行的重排任务上限，必须大于 0。

        返回：
            无。

        异常：
            ValueError: batch_size 或 max_concurrency 小于等于 0 时抛出。

        副作用：
            构造时不加载模型、不访问网络；首次 warmup / rerank 时才加载模型。
        """

        if batch_size <= 0:
            raise ValueError("batch_size 必须大于 0")
        if max_concurrency <= 0:
            raise ValueError("max_concurrency 必须大于 0")
        self._batch_size = batch_size
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._load_lock = asyncio.Lock()
        self._model: TextCrossEncoder | None = None

        settings = get_settings()
        p = Path(settings.fastembed_cache_path).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        self._cache_dir = str(p.resolve())

    async def warmup(self) -> None:
        """加载模型并做一次预热打分。

        返回：
            无。

        异常：
            模型加载或推理失败时原样上抛。

        副作用：
            首次调用会加载/下载模型；打分结果被丢弃，不进入业务结果。
        """

        await self.rerank(_WARMUP_QUERY, [_WARMUP_DOCUMENT], top_k=1)

    async def rerank(self, query: str, documents: Sequence[str], *, top_k: int) -> list[RerankHit]:
        """对候选片段打分并返回 Top-K。

        参数：
            query: 用户问题（或改写后的独立问题），不能为空白。
            documents: 候选片段文本序列；允许为空。
            top_k: 返回条数，必须大于 0；大于候选数时按候选数返回。

        返回：
            按 score 降序排列的 RerankHit 列表；documents 为空时返回空列表；
            分数相同按下标升序，保证相同输入得到相同顺序。

        异常：
            ValueError: query 为空白或 top_k <= 0 时抛出。
            RuntimeError: 模型返回的分数数量与候选数不一致时抛出。

        副作用：
            首次调用加载模型；CPU 推理在线程池执行，semaphore 限制同时推理数。
        """

        if not query.strip():
            raise ValueError("query 不能为空")
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        if not documents:
            return []

        text_list = list(documents)
        model = await self._ensure_model()
        async with self._semaphore:
            raw_scores = await asyncio.to_thread(self._rerank_sync, model, query, text_list)
        if len(raw_scores) != len(text_list):
            raise RuntimeError(f"重排模型返回 {len(raw_scores)} 个分数，期望 {len(text_list)} 个")

        # 先把 logit 转成概率再排序：概率有 0–1 的绝对含义，阈值才能跨问题复用
        hits = [
            RerankHit(index=index, score=_sigmoid(score)) for index, score in enumerate(raw_scores)
        ]
        # 先按分数降序、再按下标升序：排序必须稳定，评测结果才可复现
        hits.sort(key=lambda hit: (-hit.score, hit.index))
        return hits[:top_k]

    async def _ensure_model(self) -> TextCrossEncoder:
        """惰性加载 fastembed 交叉编码器，并保证并发调用只加载一次。

        返回：
            已加载的 TextCrossEncoder 实例。

        异常：
            模型加载或下载失败时，异常原样向上抛出，由上层任务失败处理。

        副作用：
            首次调用可能下载模型文件到 fastembed 缓存目录。
        """

        if self._model is not None:
            return self._model

        async with self._load_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(
                    TextCrossEncoder,
                    model_name=RERANKER_MODEL_NAME,
                    cache_dir=self._cache_dir,  # 必须是你下载模型的那个绝对路径
                    local_files_only=True,  # 关键：禁止任何联网
                )
        return self._model

    def _rerank_sync(
        self, model: TextCrossEncoder, query: str, documents: list[str]
    ) -> list[float]:
        """在线程里同步执行 rerank，把生成器消耗成列表。

        参数：
            model: 已加载的模型。
            query: 查询文本，非空。
            documents: 候选片段列表，非空。

        返回：
            与 documents 顺序一一对应的原始分数（logit）。

        副作用：
            无（模型内部可能维护 ONNX 会话状态）。
        """

        # rerank 返回生成器：必须在线程里 list() 消费完，不能把生成器带回事件循环
        return [
            float(score) for score in model.rerank(query, documents, batch_size=self._batch_size)
        ]


def _sigmoid(value: float) -> float:
    """把 logit 转成 (0, 1) 区间内的相关概率。

    参数：
        value: 模型输出的原始分数（logit），可为任意有限实数。

    返回：
        sigmoid(value)，截断到 [_MIN_PROBABILITY, 1 - _MIN_PROBABILITY]。

    副作用：
        纯函数，无副作用；分正负两支计算，避免 math.exp 越界（溢出抛 OverflowError）。
    """

    if value >= 0:
        # 正数取 exp(-value) 落在 (0, 1]，不会溢出
        z = math.exp(-value)
        probability = 1.0 / (1.0 + z)
    else:
        # 负数取 exp(value) 落在 (0, 1]，避免直接 exp(-value) 上溢
        z = math.exp(value)
        probability = z / (1.0 + z)
    # 截断到开区间：满分和零分会让“分数 >= 阈值”的边界比较失去意义
    return min(max(probability, _MIN_PROBABILITY), 1.0 - _MIN_PROBABILITY)
