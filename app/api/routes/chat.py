# 文件：app/api/routes/chat.py
"""流式对话路由。

职责：
    把 ChatRequest 变成一条 SSE 流：meta → delta* → usage → done；
    出错时发 error 帧；客户端断开时关闭上游流。

边界：
    不拼 prompt（1.4）、不做会话记忆（1.3）、不做限流（1.5）。

依赖：
    sse-starlette、app.llm.*、app.schemas.chat。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import cast

from fastapi import APIRouter, Request
from openai.types.chat import ChatCompletionMessageParam
from sse_starlette.sse import EventSourceResponse

from app.api.deps import get_llm_client
from app.core.errors import AppError
from app.core.logging import get_logger
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose
from app.llm.stream import sse_event
from app.llm.usage import TokenUsage, estimate_cost
from app.schemas.chat import ChatRequest

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/chat", tags=["chat"])

# 心跳间隔（秒）：必须小于链路上最短的空闲超时
_HEARTBEAT_S = 15


async def event_stream(
    client: DeepSeekClient,
    payload: ChatRequest,
    *,
    request_id: str,
    model: str,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[dict[str, str]]:
    """生成一条完整的 SSE 事件序列。

    参数：
        client: 模型客户端（测试里可注入假实现）。
        payload: 已校验的请求体。
        request_id: 本次请求 ID，写进 meta 与 error 帧。
        model: 模型名，用于成本计算。
        is_disconnected: 可选的断连检查函数；测试里传 None。

    返回：
        异步迭代器，逐条产出 sse-starlette 需要的事件字典。

    规则：
        1. 先发 meta，让客户端立刻知道连接建立；
        2. 循环里检查断连，发现客户端走了就停止生成；
        3. 任何错误都发 error 帧，不再改 HTTP 状态码；
        4. finally 里关闭上游流，避免继续计费。
    """

    # 记录开始时刻，用 perf_counter 测高精度耗时（不受系统时钟调整影响）
    started = time.perf_counter()
    chars = 0
    usage: TokenUsage | None = None
    finish_reason: str | None = None

    # 把 Pydantic 消息模型转成 OpenAI SDK 要求的纯 dict 列表
    messages = cast(
        "list[ChatCompletionMessageParam]",  # cast 只影响类型检查，运行时原样返回
        [{"role": message.role.value, "content": message.content} for message in payload.messages],
    )

    # 第一帧：立即告诉客户端连接已建立，带上请求 ID 和协议版本
    yield sse_event("meta", {"request_id": request_id, "protocol": "v1"})

    # 发起上游流式请求，指定用途（ONLINE 决定用哪把 key/哪种计费）和温度
    stream = client.stream_chat(
        messages,
        purpose=KeyPurpose.ONLINE,
        temperature=payload.temperature,
    )

    try:
        # 逐块消费上游流
        async for chunk in stream:
            # 双保险之一：有数据但客户端已经走了，就别再往下生成
            if is_disconnected is not None and await is_disconnected():
                logger.info("chat_client_disconnected", request_id=request_id, chars=chars)
                break

            # 有增量文本就累加长度并推给客户端
            if chunk.delta:
                chars += len(chunk.delta)
                yield sse_event("delta", {"text": chunk.delta})

            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

            if chunk.usage is not None:
                usage = chunk.usage

    except asyncio.CancelledError:
        # 双保险之二：服务器取消生成器（客户端断开/超时），必须记日志并向上抛
        logger.info("chat_stream_cancelled", request_id=request_id, chars=chars)
        raise
    except AppError as exc:
        # 业务层已知错误：转成标准 error 帧发给客户端，HTTP 状态码保持 200
        yield sse_event("error", exc.to_payload(request_id))
        return
    except Exception:
        logger.exception("chat_stream_failed", request_id=request_id)
        yield sse_event(
            "error",
            {
                "code": "INTERNAL",
                "message": "服务内部错误",
                "request_id": request_id,
                "retryable": False,
            },
        )
        return
    finally:
        # 无论怎么结束都要关闭上游流；close 会触发 HTTP 连接中断
        await stream.aclose()

    if usage is not None:
        # Decimal 不能直接 JSON 序列化，转成字符串保留精度
        cost = estimate_cost(model, usage)
        yield sse_event(
            "usage",
            {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cache_hit_tokens": usage.cache_hit_tokens,
                "cost_cny": str(cost),
            },
        )

    yield sse_event(
        "done",
        {
            "finish_reason": finish_reason or "stop",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "chars": chars,
        },
    )

    logger.info(
        "chat_completed",
        request_id=request_id,
        chars=chars,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )


# @router.post：注册 POST 路由；这里返回 EventSourceResponse，
# 状态码在返回时固定为 200，之后的错误只能通过 error 事件表达
@router.post("/stream", summary="流式对话")
async def chat_stream(payload: ChatRequest, request: Request) -> EventSourceResponse:
    """流式对话接口。

    参数：
        payload: 请求体，至少一条消息。
        request: 当前请求；用于取客户端、request_id 与断连检查。

    返回：
        EventSourceResponse；内容类型为 text/event-stream。

    规则：
        - ping=15 让 sse-starlette 每 15 秒发一次注释心跳；
        - X-Accel-Buffering: no 让 Nginx 不缓冲。
    """

    client = get_llm_client(request)
    settings = request.app.state.settings
    request_id = getattr(request.state, "request_id", "-")

    generator = event_stream(
        client,
        payload,
        request_id=request_id,
        model=settings.deepseek_model,
        is_disconnected=request.is_disconnected,
    )

    return EventSourceResponse(
        generator,
        ping=_HEARTBEAT_S,
        headers={
            "Cache-Control": "no-cache",
            # 双保险：即使 Nginx 没配 proxy_buffering off，也不缓冲
            "X-Accel-Buffering": "no",
        },
    )
