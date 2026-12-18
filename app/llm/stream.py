# 文件：app/llm/stream.py
"""流式数据结构与 SSE 编码。

职责：
    定义"一段流式输出"的数据结构，以及把事件编码成 SSE 字典的工具函数。

边界：
    不认识 FastAPI，也不认识模型 SDK；只做数据与文本。

依赖：
    标准库 json；app.llm.usage。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from app.llm.usage import TokenUsage


@dataclass(frozen=True)
class StreamChunk:
    """流式输出的一段。

    Attributes:
        delta: 本次新增的文本；可能为空串（例如只带 finish_reason 的块）。
        reasoning: 本次新增的思考文本（DeepSeek 的 reasoning_content）；可能为空串。
        finish_reason: 结束原因，通常是 "stop" / "length"；中间块为 None。
        usage: 用量；只有最后一个块可能有值。
        model: 上游返回的模型名；用于 generation span 与计费。
        key_alias: 本次使用的 Key 别名（online / standby 等）；用于成本归因。
    """

    delta: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    usage: TokenUsage | None = None
    model: str | None = None
    key_alias: str | None = None


def sse_event(event: str, data: Mapping[str, Any]) -> dict[str, str]:
    """把事件编码成 sse-starlette 需要的字典。

    参数：
        event: 事件名，例如 "delta"。
        data: 事件负载，必须可 JSON 序列化（Decimal 请先转成字符串）。

    返回：
        {"event": ..., "data": ...}；data 是紧凑 JSON，带中文不转义。

    规则：
        不允许在 data 里放换行——JSON 会把换行转义成 \\n，SSE 仍是单行。
    """

    return {
        "event": event,
        "data": json.dumps(data, ensure_ascii=False, separators=(",", ":")),
    }
