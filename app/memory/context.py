# 文件：app/memory/context.py
"""上下文预算与裁剪。

职责：
    估算文本 token 数，并按预算把历史裁成"能放进模型窗口"的消息列表。

边界：
    不做存储（store 负责）；不做 prompt 模板（1.4）。

依赖：
    仅 app.schemas.chat。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from app.schemas.chat import ChatMessage

# 英文/符号按 0.3 token/字符估算；中文按 1 token/字符
_NON_CJK_RATIO = 0.3


def estimate_tokens(text: str) -> int:
    """估算一段文本的 token 数。

    参数：
        text: 任意文本；允许为空。

    返回：
        估算值，至少 1（空串也占一个位置，便于预算计算）。

    规则：
        中文按 1 字 1 token，其余按 0.3 token/字符；
        宁可高估，也不要低估导致超窗。
    """

    if not text:
        return 1

    cjk = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    others = len(text) - cjk
    return max(1, math.ceil(cjk + others * _NON_CJK_RATIO))


def build_context(
    history: Sequence[ChatMessage],
    *,
    new_user_message: str,
    max_tokens: int,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    """按预算裁剪历史，拼出本次请求的消息列表。

    参数：
        history: 历史消息（时间正序，不含本轮新问题）。
        new_user_message: 本轮新问题，永远保留。
        max_tokens: 上下文预算（含 system 与新问题）。
        system_prompt: 可选的 system 提示；为 None 时不放。

    返回：
        OpenAI 格式的消息列表：system（可选）+ 若干历史 + 新问题。

    规则：
        1. system 与最新问题先占预算；
        2. 从最新历史往前取，装不下就停；
        3. 取出的历史按原顺序放回，保证对话自然。
    """

    budget = max_tokens

    prefix: list[dict[str, Any]] = []
    if system_prompt:
        prefix.append({"role": "system", "content": system_prompt})
        budget -= estimate_tokens(system_prompt)

    # 给新问题预留预算：即使历史再长，新问题也必须能进去
    budget -= estimate_tokens(new_user_message)

    selected: list[ChatMessage] = []
    for message in reversed(history):
        cost = estimate_tokens(message.content)
        if cost > budget:
            break
        budget -= cost
        selected.append(message)

    selected.reverse()

    messages: list[dict[str, Any]] = [
        {"role": message.role.value, "content": message.content} for message in selected
    ]
    messages.append({"role": "user", "content": new_user_message})
    return prefix + messages
