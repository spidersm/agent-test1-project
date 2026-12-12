# 文件：app/schemas/chat.py
"""对话接口的请求模型。

职责：
    定义消息角色、单条消息、整个请求的字段与约束。

边界：
    不做 prompt 拼装（1.4）；不做会话存储（1.3）。

依赖：
    仅 pydantic。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class ChatRole(StrEnum):
    """消息角色。取值与 OpenAI 协议一致。"""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class ChatMessage(BaseModel):
    """一条对话消息。

    Attributes:
        role: 角色，必须是 system / user / assistant 之一。
        content: 消息正文；1–8000 字符。
    """

    role: ChatRole
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """流式对话的请求体。

    Attributes:
        session_id: 会话标识，8–64 位，可选；不传则本次请求不读写历史（无状态模式）。
        messages: 消息列表，1–50 条；最后一条视为本轮的新问题。
        temperature: 采样温度，0–2；默认 0.2。
    """

    session_id: str | None = Field(default=None, min_length=8, max_length=64)
    messages: list[ChatMessage] = Field(min_length=1, max_length=50)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
