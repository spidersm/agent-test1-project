# 文件：app/llm/usage.py
"""Token 用量与成本计算。

职责：
    定义用量数据结构，并按价格表算出人民币成本。

边界：
    不做持久化（记账在 1.2 的 usage 表里）；不做缓存命中率的统计聚合。

依赖：
    app.llm.pricing。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from app.llm.pricing import price_for


@dataclass(frozen=True)
class TokenUsage:
    """一次调用的 token 用量。

    Attributes:
        prompt_tokens: 输入 token 总数（包含命中与未命中）。
        completion_tokens: 输出 token 数。
        cache_hit_tokens: 命中上下文缓存的输入 token 数，默认 0。
    """

    prompt_tokens: int
    completion_tokens: int
    cache_hit_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        """输入 + 输出的总 token 数。"""

        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        """输入 token 的缓存命中率，范围 0.0–1.0；输入为 0 时返回 0.0。"""

        if self.prompt_tokens <= 0:
            return 0.0
        return self.cache_hit_tokens / self.prompt_tokens


def estimate_cost(model: str, usage: TokenUsage) -> Decimal:
    """按价格表计算一次调用的成本。

    参数：
        model: 模型名，必须已在价格表登记。
        usage: 本次调用的 token 用量。

    返回：
        人民币成本，保留 6 位小数（便于累加不丢精度）。

    异常：
        KeyError: 模型未登记价格时由 price_for 抛出。

    规则：
        命中数可能大于输入总数（异常响应），这里做一次下限保护，避免算出负数。
    """

    price = price_for(model)

    hit_tokens = min(max(usage.cache_hit_tokens, 0), usage.prompt_tokens)
    miss_tokens = usage.prompt_tokens - hit_tokens

    cost = (
        Decimal(miss_tokens) / Decimal(1000) * price.input_per_1k
        + Decimal(hit_tokens) / Decimal(1000) * price.cache_hit_input_per_1k
        + Decimal(usage.completion_tokens) / Decimal(1000) * price.output_per_1k
    )
    return cost.quantize(Decimal("0.000001"))
