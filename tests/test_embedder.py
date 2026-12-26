# 文件：tests/test_embedder.py
"""步骤 2.2 本地向量化封装的单元测试。

不下载真实模型：用 monkeypatch 把 TextEmbedding 换成假模型，验证
passage/query 方法选择、批量大小、线程池执行与信号量限并发。
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterable, Iterator

import pytest

from app.rag import embedder as embedder_module
from app.rag.embedder import EMBEDDING_DIMENSION, FastEmbedder


def _vector(text: str) -> list[float]:
    """生成固定 512 维的确定性假向量。

    参数：
        text: 任意文本。

    返回：
        512 维浮点列表；首维由文本长度决定，其余为 0。
    """

    return [float(len(text) % 7)] + [0.0] * (EMBEDDING_DIMENSION - 1)


class _FakeTextEmbedding:
    """替身模型：记录调用、可注入延迟，不访问网络。"""

    instances = 0
    last_instance: _FakeTextEmbedding | None = None
    delay_s = 0.0

    def __init__(self, *, model_name: str = "", **kwargs) -> None:
        """记录一次模型加载。

        参数：
            model_name: FastEmbedder 传入的模型名。
        """

        type(self).instances += 1
        type(self).last_instance = self
        self.model_name = model_name
        self.passage_calls: list[tuple[list[str], int]] = []
        self.query_calls: list[tuple[list[str], int]] = []
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()
        self.kwargs = kwargs
        # 如需断言 cache_dir 被传入，可以记录：
        self.cache_dir = kwargs.get("cache_dir")

    def _enter(self) -> None:
        """记录一次并发进入。"""

        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)

    def _leave(self) -> None:
        """记录一次并发离开。"""

        with self._lock:
            self.active -= 1

    def passage_embed(self, texts: Iterable[str], batch_size: int = 32) -> list[list[float]]:
        """模拟文档编码。

        参数：
            texts: 待编码文本。
            batch_size: FastEmbedder 传入的批量大小。

        返回：
            与输入一一对应的假向量。
        """

        text_list = list(texts)
        self.passage_calls.append((text_list, batch_size))
        self._enter()
        try:
            if type(self).delay_s > 0:
                time.sleep(type(self).delay_s)
            return [_vector(text) for text in text_list]
        finally:
            self._leave()

    def query_embed(self, texts: Iterable[str], batch_size: int = 32) -> list[list[float]]:
        """模拟查询编码。

        参数：
            texts: 待编码查询。
            batch_size: FastEmbedder 传入的批量大小。

        返回：
            与输入一一对应的假向量。
        """

        text_list = list(texts)
        self.query_calls.append((text_list, batch_size))
        return [_vector(text) for text in text_list]


# @pytest.fixture(autouse=True)：pytest 装饰器，自动应用到本文件每个用例；
# 执行时机：用例开始前重置假模型的类级状态，避免用例之间串数据。
@pytest.fixture(autouse=True)
def _reset_fake_model() -> Iterator[None]:
    """重置假模型状态。

    返回：
        生成器；yield 后 pytest 继续执行用例。
    """

    _FakeTextEmbedding.instances = 0
    _FakeTextEmbedding.last_instance = None
    _FakeTextEmbedding.delay_s = 0.0
    yield


async def _count_ticks_until(stop: asyncio.Event) -> int:
    """在 stop 置位前反复让出事件循环并计数。

    参数：
        stop: 置位后结束计数的的事件。

    返回：
        让出事件循环的次数。
    """

    ticks = 0
    while not stop.is_set():
        ticks += 1
        await asyncio.sleep(0.01)
    return ticks


async def test_embed_passages_uses_passage_embed_and_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """passage 编码走 passage_embed，并把 batch_size 传给模型。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)

    embedder = FastEmbedder(batch_size=32)
    vectors = await embedder.embed_passages(["第一段", "第二段"])

    model = _FakeTextEmbedding.last_instance
    assert model is not None
    assert len(vectors) == 2
    assert all(len(vector) == EMBEDDING_DIMENSION for vector in vectors)
    assert model.passage_calls == [(["第一段", "第二段"], 32)]
    assert model.query_calls == []


async def test_embed_query_uses_query_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    """query 编码走 query_embed，不能误用 passage_embed。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)

    embedder = FastEmbedder()
    vector = await embedder.embed_query("年假怎么计算")

    model = _FakeTextEmbedding.last_instance
    assert model is not None
    assert len(vector) == EMBEDDING_DIMENSION
    assert model.query_calls == [(["年假怎么计算"], 32)]
    assert model.passage_calls == []


async def test_warmup_loads_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """重复 warmup 只加载一次模型。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)

    embedder = FastEmbedder()
    await embedder.warmup()
    await embedder.warmup()

    assert _FakeTextEmbedding.instances == 1


async def test_embed_passages_does_not_block_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同步编码放到线程池后，事件循环仍能持续调度其他协程。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)
    _FakeTextEmbedding.delay_s = 0.2

    embedder = FastEmbedder()
    stop = asyncio.Event()
    ticker = asyncio.create_task(_count_ticks_until(stop))

    await embedder.embed_passages(["慢任务"])
    stop.set()
    ticks = await ticker

    assert ticks >= 5


async def test_semaphore_limits_concurrent_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """信号量把同时进行的同步编码限制在 max_concurrency 内。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)
    _FakeTextEmbedding.delay_s = 0.05

    embedder = FastEmbedder(max_concurrency=2)
    await asyncio.gather(*(embedder.embed_passages([f"文本{index}"]) for index in range(4)))

    model = _FakeTextEmbedding.last_instance
    assert model is not None
    assert model.max_active == 2


def test_dimension_is_locked_to_512() -> None:
    """路线锁定 bge-small-zh-v1.5，维度固定为 512。"""

    assert FastEmbedder().dimension == 512
    assert EMBEDDING_DIMENSION == 512


async def test_blank_query_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """空查询在加载模型之前就被拒绝。"""

    monkeypatch.setattr(embedder_module, "TextEmbedding", _FakeTextEmbedding)

    embedder = FastEmbedder()
    with pytest.raises(ValueError):
        await embedder.embed_query("   ")

    assert _FakeTextEmbedding.instances == 0
