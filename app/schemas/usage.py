# 文件：app/schemas/usage.py
"""用量查询接口的响应模型。

职责：
    描述"某个用户某一天"的用量聚合结果。

边界：
    不做 SQL 聚合（app.llm.usage_store 负责）；
    不返回单条请求明细。

依赖：
    仅 pydantic 与标准库 datetime。
"""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class UsageMeOut(BaseModel):
    """当前用户的当日用量。

    Attributes:
        day: 统计日（UTC 自然日），格式 YYYY-MM-DD。
        requests: 当日完成的请求数。
        prompt_tokens: 输入 token 总和。
        completion_tokens: 输出 token 总和（含思考 token）。
        cache_hit_tokens: 输入中命中上下文缓存的 token 总和。
        total_tokens: 输入 + 输出。
        cost_cny: 人民币成本字符串，保留 6 位小数，避免浮点误差。
    """

    day: date = Field(description="统计日（UTC 自然日）")
    requests: int = Field(ge=0, description="当日请求数")
    prompt_tokens: int = Field(ge=0, description="输入 token 总数")
    completion_tokens: int = Field(ge=0, description="输出 token 总数")
    cache_hit_tokens: int = Field(ge=0, description="输入缓存命中 token 数")
    total_tokens: int = Field(ge=0, description="总 token 数")
    cost_cny: str = Field(description="人民币成本，字符串保留 6 位小数")
