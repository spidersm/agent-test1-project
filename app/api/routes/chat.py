# 文件：app/api/routes/chat.py
"""流式对话路由。

职责：
    停机/熔断/租约检查 → 取历史 → 按预算拼 system prompt 与上下文 → SSE 输出 → 落库本轮问答；
    把 ChatRequest 变成一条 SSE 流：meta → delta* → usage → done；
    出错时发 error 帧；客户端断开时关闭上游流。

边界：
    不做 RAG 检索（2.x）、不做多用户鉴权（项目 A）。

依赖：
    sse-starlette、app.llm.*、app.memory.*、app.resilience.*、app.schemas.chat。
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
from app.core.errors import AppError, ConflictError, ServiceDegradedError, TooManyStreamsError
from app.core.logging import get_logger
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose
from app.llm.prompts import PROMPT_VERSION, build_system_prompt
from app.llm.stream import sse_event
from app.llm.usage import TokenUsage, estimate_cost
from app.memory.context import build_context
from app.memory.store import SessionStore
from app.resilience.breaker import CircuitBreaker
from app.resilience.drain import DrainController
from app.resilience.lease import StreamLeaseManager
from app.schemas.chat import ChatMessage, ChatRequest, ChatRole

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
    store: SessionStore | None = None,
    max_context_tokens: int = 6000,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    breaker: CircuitBreaker | None = None,
    leases: StreamLeaseManager | None = None,
    drain: DrainController | None = None,
    user_id: str = "anonymous",
) -> AsyncIterator[dict[str, str]]:
    """生成一条完整的 SSE 事件序列。

    参数：
        client: 模型客户端（测试里可注入假实现）。
        payload: 已校验的请求体。
        request_id: 本次请求 ID，写进 meta 与 error 帧。
        model: 模型名，用于成本计算。
        store: 会话存储；None 表示不落库（仅供单测直接调用生成器）。
        max_context_tokens: 上下文 token 预算。
        is_disconnected: 可选的断连检查函数；测试里传 None。
        breaker: 熔断器；None 表示未启用（单测直接装配 app）。
        leases: 并发租约；None 表示未启用。
        drain: 停机控制器；None 表示未启用。
        user_id: 租约归属的用户标识。

    返回：
        异步迭代器，逐条产出 sse-starlette 需要的事件字典。

    规则：
        1. 先发 meta，让客户端立刻知道连接建立；(1.2)
        2. 循环里检查断连，发现客户端走了就停止生成；(1.2)
        3. 任何错误都发 error 帧，不再改 HTTP 状态码；(1.2)

        1. 先取历史并落库本轮问题，再开始流式；
        2. 正常结束后落库 assistant 回答；
        3. 断连时只保留问题，不落库半截回答；
        4. finally 里关闭上游流，避免继续计费。
        5. 结束时（正常/异常/取消）都要释放租约并注销在途计数；
        6. 上游成功 record_success，失败 record_failure；
        7. 长流按 renew_interval 续租，避免 TTL 到期被误回收。
    """

    # 记录开始时刻，用 perf_counter 测高精度耗时（不受系统时钟调整影响）
    started = time.perf_counter()
    chars = 0
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    text_parts: list[str] = []
    aborted = False
    # 记录上次续租时间
    last_renew = time.monotonic()

    question = payload.messages[-1]
    session_id = payload.session_id

    if store is None or session_id is None:
        # 无状态模式（或单测直接调用）：只带当前问题，不读写历史
        context = [
            {"role": "system", "content": build_system_prompt()},
            {"role": "user", "content": question.content},
        ]
    else:
        # 历史 + 本轮问题；system 由 build_context 放在最前面
        history = await store.load_messages(session_id)
        context = build_context(
            history,
            new_user_message=question.content,
            max_tokens=max_context_tokens,
            system_prompt=build_system_prompt(),
        )
        # 先把问题落库：即使随后客户端断开，上文的"提问"也要留下
        await store.append_messages(session_id, [question])

    # 把 Pydantic 消息模型转成 OpenAI SDK 要求的纯 dict 列表
    messages = cast("list[ChatCompletionMessageParam]", context)

    # 第一帧：立即告诉客户端连接已建立，带上请求 ID 和协议版本
    yield sse_event(
        "meta",
        {
            "request_id": request_id,
            "protocol": "v1",
            # meta 带上 prompt 版本
            "prompt_version": PROMPT_VERSION,
        },
    )

    # 发起上游流式请求，指定用途（ONLINE 决定用哪把 key/哪种计费）和温度
    stream = client.stream_chat(
        messages,
        purpose=KeyPurpose.ONLINE,
        temperature=payload.temperature,
    )

    try:
        # 逐块消费上游流
        async for chunk in stream:
            # 长流续租：按 TTL 的三分之一刷新，避免被误判为超限或过期
            if leases is not None and time.monotonic() - last_renew >= leases.renew_interval_s:
                await leases.renew(user_id)
                last_renew = time.monotonic()

            # 双保险之一：有数据但客户端已经走了，就别再往下生成
            if is_disconnected is not None and await is_disconnected():
                logger.info("chat_client_disconnected", request_id=request_id, chars=chars)
                # 记录断连状态
                aborted = True
                break

            # 有增量文本就累加长度并推给客户端
            if chunk.delta:
                chars += len(chunk.delta)
                text_parts.append(chunk.delta)
                yield sse_event("delta", {"text": chunk.delta})

            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason

            if chunk.usage is not None:
                usage = chunk.usage

    except asyncio.CancelledError:
        # 双保险之二：服务器取消生成器（客户端断开/超时），必须记日志并向上抛
        if breaker is not None:
            await breaker.record_failure()
        logger.info("chat_stream_cancelled", request_id=request_id, chars=chars)
        raise
    except AppError as exc:
        # 先记录熔断，再发错误帧；4xx 是请求问题，不算上游故障
        if breaker is not None and exc.http_status >= 500:
            await breaker.record_failure()
        # 业务层已知错误：转成标准 error 帧发给客户端，HTTP 状态码保持 200
        yield sse_event("error", exc.to_payload(request_id))
        return
    except Exception:
        if breaker is not None:
            await breaker.record_failure()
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
        # 结束时释放租约与计数
        if leases is not None:
            await leases.release(user_id)
        if drain is not None:
            await drain.leave()

    # 成功时重置熔断
    if breaker is not None:
        await breaker.record_success()

    # 只有完整回答才落库；半截回答会把上下文搞乱
    if not aborted and text_parts and store is not None and session_id is not None:
        await store.append_messages(
            session_id,
            [ChatMessage(role=ChatRole.ASSISTANT, content="".join(text_parts))],
        )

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

    异常：
        ConflictError: 同一个 request_id 重复提交时返回 409。
        TooManyStreamsError: 单用户或全局并发流超限时返回 429。
        ServiceDegradedError: 正在停机或熔断打开时返回 503。

    规则：
        - ping=15 让 sse-starlette 每 15 秒发一次注释心跳；
        - X-Accel-Buffering: no 让 Nginx 不缓冲。
    """

    client = get_llm_client(request)
    settings = request.app.state.settings
    request_id = getattr(request.state, "request_id", "-")
    # 接口增加停机熔断与租约检查
    user_id = getattr(request.state, "user_id", None) or "anonymous"

    # 单测直接装配 app 时这些对象可能不存在，按"未启用"处理
    drain: DrainController | None = getattr(request.app.state, "drain", None)
    breaker: CircuitBreaker | None = getattr(request.app.state, "breaker", None)
    leases: StreamLeaseManager | None = getattr(request.app.state, "leases", None)

    if drain is not None and not await drain.enter():
        raise ServiceDegradedError("服务正在关闭，请稍后再试")

    lease_held = False

    try:
        if breaker is not None and not await breaker.allow():
            raise ServiceDegradedError("模型服务暂时不可用，请稍后重试")

        if leases is not None:
            if not await leases.acquire(user_id):
                raise TooManyStreamsError()
            lease_held = True

        # 没有 Redis（例如单测直接装配 app）时退化为无状态：不落库、不做幂等
        redis = getattr(request.app.state, "redis", None)
        store: SessionStore | None = None
        if redis is not None:
            store = SessionStore(
                redis,
                ttl_s=settings.chat_session_ttl_s,
                max_messages=settings.chat_history_messages,
            )
            if not await store.acquire_request(request_id):
                raise ConflictError("请求重复提交，请勿重复发送")

        generator = event_stream(
            client,
            payload,
            request_id=request_id,
            model=settings.deepseek_model,
            store=store,
            max_context_tokens=settings.chat_context_tokens,
            is_disconnected=request.is_disconnected,
            breaker=breaker,
            leases=leases,
            drain=drain,
            user_id=user_id,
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

    except Exception:
        # 没能把响应交出去：租约与在途计数必须立刻还回去
        if lease_held and leases is not None:
            await leases.release(user_id)
        if drain is not None:
            await drain.leave()
        raise
