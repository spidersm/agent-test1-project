# 文件：scripts/smoke_llm.py
"""手工冒烟：真实调用一次 DeepSeek，打印用量与成本。

用法：
    uv run python -m scripts.smoke_llm

注意：
    会消耗真实额度（一次约几分钱），只在本地手动执行，不要放进 CI。
"""

from __future__ import annotations

import asyncio

from app.core.config import get_settings
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose


async def main() -> None:
    """发一条最简消息，打印结果与用量。

    返回：
        无。

    副作用：
        发起一次真实 API 调用；无论成功失败都会关闭连接池。
    """

    settings = get_settings()
    client = DeepSeekClient(settings)

    try:
        result = await client.chat(
            [{"role": "user", "content": "用简短一句话介绍你自己"}],
            purpose=KeyPurpose.DEV,
        )
    finally:
        await client.aclose()

    print("内容：", result.content)
    print("模型：", result.model)
    print("Key：", result.key_alias)
    print("输入 token：", result.usage.prompt_tokens)
    print("输出 token：", result.usage.completion_tokens)
    print("缓存命中：", result.usage.cache_hit_tokens)
    print("命中率：", f"{result.usage.cache_hit_rate:.1%}")
    print("成本（元）：", result.cost_cny)
    print("耗时（ms）：", result.latency_ms)


if __name__ == "__main__":
    # asyncio.run：创建事件循环、执行 main、收尾；脚本入口只能这样起
    asyncio.run(main())
