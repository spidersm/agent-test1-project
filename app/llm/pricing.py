# 文件：app/llm/pricing.py
"""模型价格表。

职责：
    集中维护"每 1K token 多少钱"，供成本计算使用。

边界：
    不含任何业务逻辑；不含汇率换算（全部人民币计价）。

依赖：
    仅标准库 decimal。
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class ModelPrice:
    """单个模型的价格（人民币 / 1K token）。

    Attributes:
        input_per_1k: 未命中缓存的输入单价。
        cache_hit_input_per_1k: 命中缓存的输入单价，通常远低于未命中。
        output_per_1k: 输出单价。
    """

    input_per_1k: Decimal
    cache_hit_input_per_1k: Decimal
    output_per_1k: Decimal


# 价格以 DeepSeek 官网价目为准（示例值，写文档时的口径）。
# 调价时只改这里，业务代码里不允许出现单价数字。
PRICES: dict[str, ModelPrice] = {
    "deepseek-flash": ModelPrice(
        input_per_1k=Decimal("0.002"),
        cache_hit_input_per_1k=Decimal("0.0002"),
        output_per_1k=Decimal("0.003"),
    ),
}


def price_for(model: str) -> ModelPrice:
    """按模型名取价格。

    参数：
        model: 上游返回的模型名，例如 "deepseek-flash"。

    返回：
        对应的 ModelPrice。

    异常：
        KeyError: 模型未登记时抛出。这里是"配置错误"而不是"运行时错误"，
                  宁可让调用失败，也不要静默按错误单价计费。
    """

    if model not in PRICES:
        raise KeyError(f"未登记价格的模型：{model}，请先更新 app/llm/pricing.py")
    return PRICES[model]
