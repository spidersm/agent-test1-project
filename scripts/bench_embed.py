# 文件：scripts/bench_embed.py
"""用真实 fastembed 模型测量 1000 条文本的编码耗时。

职责：
    手动运行本脚本，打印编码条数、向量维度、总耗时与平均每条耗时；
    用于满足步骤 2.2 的“编码 1000 条耗时打点”验证。

边界：
    只做基准，不入库、不访问 Qdrant；首次运行会下载模型，耗时不计入结果。

依赖：
    app.rag.embedder.FastEmbedder；需要网络或已预热好的 fastembed 缓存。
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

from app.rag.embedder import FastEmbedder

# 基准条数与文本；文本长度接近真实 chunk，避免测成空串编码。
_BENCHMARK_COUNT = 1000
_BENCHMARK_TEXT = "员工累计工作满 1 年可享受年假，满 10 年可享受 10 天年假。" * 2

# 让脚本从项目根目录导入 app 包：scripts/ -> 项目根
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


async def main() -> None:
    """加载模型、预热并测量 1000 条 passage 编码耗时。

    参数：
        无。

    返回：
        无。

    异常：
        模型加载/下载失败时原样上抛。

    副作用：
        首次运行会下载模型到 fastembed 缓存目录；只打印结果。
    """

    embedder = FastEmbedder()
    # 预热不计入耗时，避免把模型加载和 ONNX 初始化时间算进编码结果
    await embedder.warmup()
    started = time.perf_counter()
    vectors = await embedder.embed_passages([_BENCHMARK_TEXT] * _BENCHMARK_COUNT)
    elapsed = time.perf_counter() - started
    per_item_ms = elapsed / len(vectors) * 1000

    print(f"编码条数：{len(vectors)}")
    print(f"向量维度：{len(vectors[0])}")
    print(f"总耗时：{elapsed:.2f}s")
    print(f"平均：{per_item_ms:.1f} ms/条")


if __name__ == "__main__":
    asyncio.run(main())
