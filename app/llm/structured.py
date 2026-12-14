# 文件：app/llm/structured.py
"""结构化输出：JSON 模式 + Pydantic 校验 + 一次修复重试。

职责：
    让"需要 JSON 的地方"拿到强类型对象，而不是裸字符串再手工解析。

边界：
    不负责重试网络错误（client.chat 已经做了）；不负责业务语义校验。

依赖：
    pydantic、app.llm.client。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar, cast

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ValidationError

from app.core.errors import ServiceDegradedError
from app.core.logging import get_logger
from app.llm.client import ChatResult, DeepSeekClient
from app.llm.keyring import KeyPurpose

logger = get_logger(__name__)

# 定义一个受约束的类型变量​ ModelT：它可以是任意类型，但必须是 BaseModel 的子类
# 对任意 Pydantic 模型都能用的泛型函数
# 类型安全：bound 保证函数体里可以放心调用 model_validate_json、.model_dump()
# 等 BaseModel 方法，mypy 不会抱怨
# 返回值精确：传入 User，返回的就是 User，不是笼统的 BaseModel
# 调用方受限：传非 BaseModel 类型会在静态检查阶段就被拦下
ModelT = TypeVar("ModelT", bound=BaseModel)


# frozen=True：实例创建后不可修改，适合作为"值对象"传递
# Generic[ModelT]：让这个结果类携带具体模型类型，StructuredResult[User] 的 value 就是 User
@dataclass(frozen=True)
class StructuredResult[ModelT: BaseModel]:
    """结构化调用的结果。

    Attributes:
        value: 通过校验的模型实例。
        chat: 最后一次调用的原始结果（含 usage 与成本）。
    """

    value: ModelT
    chat: ChatResult


def _schema_hint(schema: type[BaseModel]) -> str:
    """把 Schema 转成紧凑 JSON 文本，方便塞进修复提示。

    参数：
        schema: Pydantic 模型类。

    返回：
        单行 JSON Schema 字符串。
    """

    return json.dumps(schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))


def _repair_instruction(schema: type[BaseModel], error: Exception) -> str:
    """构造"让模型只修格式"的提示。

    参数：
        schema: 期望的模型类。
        error: 上一次解析/校验的错误。

    返回：
        一段中文指令，包含错误原因与 JSON Schema。
    """

    return (
        "上一次的输出无法解析为要求的 JSON。\n"
        f"错误：{error}\n"
        "请只输出一个 JSON 对象，不要加 Markdown 代码块，不要解释。\n"
        f"字段必须符合下面的 JSON Schema：{_schema_hint(schema)}"
    )


async def complete_json[ModelT: BaseModel](
    client: DeepSeekClient,
    messages: Sequence[ChatCompletionMessageParam],
    schema: type[ModelT],
    *,
    purpose: KeyPurpose = KeyPurpose.ONLINE,
    max_repairs: int = 1,
) -> StructuredResult[ModelT]:
    """调用模型并返回通过校验的结构化对象。

    参数：
        client: 模型客户端。
        messages: 初始消息列表（通常 system + user）。
        schema: 期望的 Pydantic 模型类。
        purpose: 使用哪类 Key。
        max_repairs: 修复次数；默认 1，失败即抛异常。

    返回：
        StructuredResult，含模型实例与最后一次的用量。

    异常：
        ServiceDegradedError: 修复次数用尽仍不合法时抛出。

    规则：
        修复时把"上次原文 + 具体错误 + JSON Schema"一起回传，温度固定 0；
        只修格式，不改业务内容。
    """

    # 复制一份消息列表，避免后续追加修复消息时污染调用方传入的原列表
    conversation: list[ChatCompletionMessageParam] = list(messages)
    last_error: Exception | None = None

    for attempt in range(max_repairs + 1):
        result = await client.chat(
            conversation,
            purpose=purpose,
            temperature=0.0,  # temperature=0.0 保证确定性输出，减少格式漂移
            response_format={"type": "json_object"},
        )

        try:
            payload = json.loads(result.content)
            # 用 Pydantic 按 schema 校验并构造强类型实例，失败抛 ValidationError
            value = schema.model_validate(payload)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            logger.warning(
                "structured_output_invalid",
                schema=schema.__name__,
                attempt=attempt + 1,
                error=type(exc).__name__,
            )
            if attempt >= max_repairs:
                break
            # 修复：带上次原文、错误与 Schema，再问一次
            conversation = [
                *conversation,
                cast(
                    "ChatCompletionMessageParam",
                    {"role": "assistant", "content": result.content},
                ),
                cast(
                    "ChatCompletionMessageParam",
                    {"role": "user", "content": _repair_instruction(schema, exc)},
                ),
            ]
            continue

        return StructuredResult(value=value, chat=result)

    raise ServiceDegradedError(
        "模型输出格式不合法",
        details={"schema": schema.__name__, "last_error": type(last_error).__name__},
    )
