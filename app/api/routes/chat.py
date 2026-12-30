# 文件：app/api/routes/chat.py
"""流式对话路由。

职责：
    鉴权后的终端入口：停机 / 限流 / 熔断 / 租约检查 → 读历史 → 按预算拼 system prompt 与上下文
      → SSE 输出 → 保存回答 → 落 usage → 输出 done；
    把 ChatRequest 变成一条 SSE 流：meta → delta* → usage → done；
    出错时发 error 帧；客户端断开时关闭上游流并释放租约。

边界：
    不做 RAG 检索（2.x）、不做 Agent 编排（3.x）；
    不做按分钟限流的算法（resilience/rate_limit.py）、不做用量 SQL（usage_store.py）。

依赖：
    sse-starlette、app.api.deps、app.llm.*、app.memory.*、app.resilience.*、
    app.schemas.chat、app.llm.usage_store。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from decimal import Decimal
from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request
from openai.types.chat import ChatCompletionMessageParam
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode
from sse_starlette.sse import EventSourceResponse
from starlette.background import BackgroundTask

from app.api.deps import get_current_user, get_llm_client
from app.core.errors import (
    AppError,
    ConflictError,
    RateLimitedError,
    ServiceDegradedError,
    TooManyStreamsError,
)
from app.core.logging import get_logger
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose
from app.llm.prompts import PROMPT_VERSION, build_system_prompt
from app.llm.stream import StreamChunk, sse_event
from app.llm.usage import TokenUsage, estimate_cost
from app.llm.usage_store import UsageStore
from app.memory.context import build_context
from app.memory.store import SessionStore
from app.resilience.breaker import BreakerPermit, CircuitBreaker
from app.resilience.drain import DrainController
from app.resilience.lease import StreamLeaseManager
from app.resilience.rate_limit import SlidingWindowRateLimiter
from app.schemas.chat import ChatMessage, ChatRequest, ChatRole

logger = get_logger(__name__)

router = APIRouter(prefix="/v1/chat", tags=["chat"])

# tracer 与租约重试常量
_tracer = trace.get_tracer(__name__)

# 心跳间隔（秒）：必须小于链路上最短的空闲超时
_HEARTBEAT_S = 15

# 第 4 条并发流被租约拒绝时，建议客户端 5 秒后再试（计划 5.5）
_LEASE_RETRY_AFTER_S = 5


async def event_stream(
    client: DeepSeekClient,
    payload: ChatRequest,
    *,
    request_id: str,
    model: str,
    store: SessionStore | None = None,
    usage_store: UsageStore | None = None,
    max_context_tokens: int = 6000,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    breaker_permit: BreakerPermit | None = None,
    leases: StreamLeaseManager | None = None,
    drain: DrainController | None = None,
    user_id: str = "anonymous",
    root_span: Span | None = None,
) -> AsyncIterator[dict[str, str]]:
    """生成一条完整的 SSE 事件序列。

    参数：
        client: 模型客户端（测试里可注入假实现）。
        payload: 已校验的请求体；`messages[-1]` 是本轮新问题。
        request_id: 本次请求 ID，写进 meta 与 error 帧。
        model: 兜底模型名，用于成本计算；上游返回的模型名优先。
        store: 会话存储；None 表示不落库（仅供单测直接调用生成器）。
        usage_store: 用量仓库；None 表示不落库（单测可直接调用生成器）。
        max_context_tokens: 上下文 token 预算。
        is_disconnected: 可选的断连检查函数；测试里传 None。
        breaker_permit: 路由准入时取得的熔断凭据；None 表示未启用。
        leases: 并发租约；None 表示未启用。
        drain: 停机控制器；None 表示未启用。
        user_id: 已认证用户；HTTP 路由必须传 JWT 的 sub。
        root_span: chat.stream 根 span；用于写 output 与首 Token 指标，可为 None。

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

        1. 任务从进入生成器开始就套 try/finally，
            任何早退都会释放 permit、关闭上游流、释放租约、注销在途计数；
        2. 客户端断开、取消、未产生上游结果时只释放 permit，不记 success/failure；
        3. usage 写入失败只记日志，不能阻止已经生成的回答；
        4. ttft 记第一个正文 delta；reasoning 只计字符，不通过 SSE 下发。

    副作用：
        读取/写入 Redis 会话、写入 MySQL 用量；可能产生模型调用；
        修改传入 root span 的属性；关闭上游流。
    """

    # 记录开始时刻，用 perf_counter 测高精度耗时（不受系统时钟调整影响）
    started = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    content_chars = 0
    reasoning_chars = 0
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    text_parts: list[str] = []
    aborted = False
    # 记录上次续租时间
    last_renew = time.monotonic()
    response_model = model
    key_alias = "unknown"
    stream: AsyncGenerator[StreamChunk, None] | None = None
    upstream_started = False

    question = payload.messages[-1]
    session_id = payload.session_id

    try:
        yield sse_event(
            "meta",
            {
                "request_id": request_id,
                "protocol": "v1",
                "prompt_version": PROMPT_VERSION,
            },
        )

        if store is None or session_id is None:
            # 无状态模式（或单测直接调用）：只带 system 与当前问题
            context = [
                {"role": "system", "content": build_system_prompt()},
                {"role": "user", "content": question.content},
            ]
        else:
            # 历史 + 本轮问题；system 由 build_context 放在最前面
            with _tracer.start_as_current_span("memory.load_context") as memory_span:
                history = await store.load_messages(session_id)
                context = build_context(
                    history,
                    new_user_message=question.content,
                    max_tokens=max_context_tokens,
                    system_prompt=build_system_prompt(),
                )
                memory_span.set_attribute("memory.history_messages", len(history))
                memory_span.set_attribute("memory.context_messages", len(context))
            # 先把问题落库：即使随后客户端断开，上文的"提问"也要留下
            await store.append_messages(session_id, [question])

        messages = cast("list[ChatCompletionMessageParam]", context)

        # 到这里才可能产生上游结果；此前的失败只能中性释放 permit
        upstream_started = True
        stream = client.stream_chat(
            messages,
            purpose=KeyPurpose.ONLINE,
            temperature=payload.temperature,
        )

        async for chunk in stream:
            # 长流续租：按 TTL 的三分之一刷新，避免被误判为超限或过期
            if leases is not None and time.monotonic() - last_renew >= leases.renew_interval_s:
                await leases.renew(user_id)
                last_renew = time.monotonic()

            # 双保险之一：有数据但客户端已经走了，就别再往下生成
            if is_disconnected is not None and await is_disconnected():
                logger.info(
                    "chat_client_disconnected",
                    request_id=request_id,
                    content_chars=content_chars,
                    reasoning_chars=reasoning_chars,
                )
                aborted = True
                break

            if chunk.reasoning:
                # 思考文本只计数，不进入 SSE delta，也不写入根 span 的 output
                reasoning_chars += len(chunk.reasoning)

            if chunk.delta:
                now = time.perf_counter()
                if first_token_at is None:
                    first_token_at = now
                    if root_span is not None and root_span.is_recording():
                        root_span.set_attribute(
                            "stream.first_token_ms",
                            int((first_token_at - started) * 1000),
                        )
                last_token_at = now
                content_chars += len(chunk.delta)
                text_parts.append(chunk.delta)
                yield sse_event("delta", {"text": chunk.delta})

            if chunk.finish_reason is not None:
                finish_reason = chunk.finish_reason
            if chunk.usage is not None:
                usage = chunk.usage
            if chunk.model:
                response_model = chunk.model
            if chunk.key_alias:
                key_alias = chunk.key_alias

        if aborted:
            if root_span is not None and root_span.is_recording():
                root_span.set_attribute("langfuse.observation.output", "".join(text_parts))
                root_span.set_attribute("stream.aborted", True)
            logger.info(
                "chat_stream_aborted",
                request_id=request_id,
                content_chars=content_chars,
                reasoning_chars=reasoning_chars,
            )
            return

        if breaker_permit is not None:
            await breaker_permit.succeed()

        # 只有完整回答才落库；半截回答会把上下文搞乱
        if text_parts and store is not None and session_id is not None:
            await store.append_messages(
                session_id,
                [ChatMessage(role=ChatRole.ASSISTANT, content="".join(text_parts))],
            )

        ttft_ms = int((first_token_at - started) * 1000) if first_token_at is not None else 0
        stream_duration_ms = (
            int((last_token_at - first_token_at) * 1000)
            if first_token_at is not None and last_token_at is not None
            else 0
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        cost: Decimal | None = None
        if usage is not None:
            cost = estimate_cost(response_model, usage)

        if usage is not None and cost is not None and usage_store is not None:
            with _tracer.start_as_current_span("usage.persist") as persist_span:
                persist_span.set_attribute("usage.prompt_tokens", usage.prompt_tokens)
                persist_span.set_attribute("usage.completion_tokens", usage.completion_tokens)
                persist_span.set_attribute("usage.cost_cny", str(cost))
                try:
                    await usage_store.record(
                        user_id=user_id,
                        request_id=request_id,
                        session_id=session_id,
                        model=response_model,
                        key_alias=key_alias,
                        usage=usage,
                        cost_cny=cost,
                        ttft_ms=ttft_ms,
                        stream_duration_ms=stream_duration_ms,
                        latency_ms=latency_ms,
                        content_chars=content_chars,
                        reasoning_chars=reasoning_chars,
                    )
                except Exception as exc:
                    # 账单失败要留痕，但不能让已经生成的回答以 error 结束
                    persist_span.record_exception(exc)
                    persist_span.set_status(Status(StatusCode.ERROR, type(exc).__name__))
                    logger.exception("usage_record_failed", request_id=request_id)

        final_text = "".join(text_parts)
        if root_span is not None and root_span.is_recording():
            root_span.set_attribute("langfuse.observation.output", final_text)
            root_span.set_attribute("content.chars", content_chars)
            root_span.set_attribute("reasoning.chars", reasoning_chars)
            root_span.set_attribute("stream.duration_ms", stream_duration_ms)

        if usage is not None and cost is not None:
            # Decimal 不能直接 JSON 序列化，转成字符串保留精度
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
                "latency_ms": latency_ms,
                "ttft_ms": ttft_ms,
                "stream_duration_ms": stream_duration_ms,
                "content_chars": content_chars,
                "reasoning_chars": reasoning_chars,
                # 兼容 1.2 的旧客户端；新客户端请使用 content_chars
                "chars": content_chars,
            },
        )

        logger.info(
            "chat_completed",
            request_id=request_id,
            session_id=session_id,
            content_chars=content_chars,
            reasoning_chars=reasoning_chars,
            latency_ms=latency_ms,
            model=response_model,
            key_alias=key_alias,
        )

    except asyncio.CancelledError:
        # 服务器取消生成器：清理由 finally 负责；客户端断开不是上游故障
        if root_span is not None and root_span.is_recording():
            root_span.set_attribute("stream.cancelled", True)
            root_span.set_attribute("langfuse.observation.output", "".join(text_parts))
        logger.info(
            "chat_stream_cancelled",
            request_id=request_id,
            content_chars=content_chars,
            reasoning_chars=reasoning_chars,
        )
        raise
    except AppError as exc:
        # 4xx 是请求问题，不算上游故障；5xx 才改变熔断状态
        if breaker_permit is not None and upstream_started and exc.http_status >= 500:
            await breaker_permit.fail()
        error_payload = exc.to_payload(request_id)
        if root_span is not None and root_span.is_recording():
            root_span.set_status(Status(StatusCode.ERROR, exc.code.value))
            root_span.set_attribute(
                "langfuse.observation.output",
                json.dumps(error_payload, ensure_ascii=False),
            )
        yield sse_event("error", error_payload)
    except Exception:
        if breaker_permit is not None and upstream_started:
            await breaker_permit.fail()
        logger.exception("chat_stream_failed", request_id=request_id)
        error_payload = {
            "code": "INTERNAL",
            "message": "服务内部错误",
            "request_id": request_id,
            "retryable": False,
        }
        if root_span is not None and root_span.is_recording():
            root_span.set_status(Status(StatusCode.ERROR, "INTERNAL"))
            root_span.set_attribute(
                "langfuse.observation.output",
                json.dumps(error_payload, ensure_ascii=False),
            )
        yield sse_event("error", error_payload)
    finally:
        # permit 先中性收尾；已提交的 permit 再次 release 是幂等 no-op
        if breaker_permit is not None:
            await breaker_permit.release()
        # 无论正常结束、异常还是取消，都必须关闭上游流、归还租约、注销在途计数
        if stream is not None:
            await stream.aclose()
        if leases is not None:
            with _tracer.start_as_current_span("sse.lease.release"):
                await leases.release(user_id)
        if drain is not None:
            await drain.leave()


# @router.post：注册 POST 路由；这里返回 EventSourceResponse，
# 状态码在返回时固定为 200，之后的错误只能通过 error 事件表达
@router.post("/stream", summary="流式对话")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    user_id: Annotated[str, Depends(get_current_user)],
) -> EventSourceResponse:
    """流式对话接口。

    参数：
        payload: 请求体，至少一条消息；最后一条是本轮问题。
        request: 当前请求；用于取客户端、配置、request_id 与断连检查。
        user_id: Bearer JWT 的 sub，由 get_current_user 注入；不能由客户端参数覆盖。

    返回：
        EventSourceResponse；内容类型为 text/event-stream。

    异常：
        UnauthenticatedError: 依赖中校验失败，返回 401。
        ConflictError: 同一个 request_id 重复提交时返回 409。
        RateLimitedError: 单用户窗口内超过 20 次/分钟，返回 429。
        TooManyStreamsError: 单用户或全局并发流超限时返回 429。
        ServiceDegradedError: 正在停机或熔断打开时返回 503。

    规则：
        - ping=15 让 sse-starlette 每 15 秒发一次注释心跳；
        - X-Accel-Buffering: no 让 Nginx 不缓冲。
        - 所有准入检查（停机、限流、熔断、租约、幂等）必须在返回响应前完成；
        - 检查通过后，permit 交给生成器结算，租约等资源由 finally 释放；
        - 返回响应前任何异常或取消都要把已占用的 permit、租约、在途计数还回去；
        - 用户身份只来自 JWT，请求头 X-User-ID 不再参与任何判断。
    """

    client = get_llm_client(request)
    settings = request.app.state.settings
    request_id = getattr(request.state, "request_id", "-")

    # 根 HTTP span 就是 chat.stream；不要为同一请求再造一层重复根 span
    root_span = trace.get_current_span()
    if root_span.is_recording():
        root_span.update_name("chat.stream")
        root_span.set_attribute("request.id", request_id)
        root_span.set_attribute("user.id", user_id)
        root_span.set_attribute("session.id", payload.session_id or "stateless")
        root_input = [
            {"role": message.role.value, "content": message.content} for message in payload.messages
        ]
        root_span.set_attribute(
            "langfuse.observation.input",
            json.dumps(root_input, ensure_ascii=False, separators=(",", ":")),
        )

    drain: DrainController | None = getattr(request.app.state, "drain", None)
    breaker: CircuitBreaker | None = getattr(request.app.state, "breaker", None)
    leases: StreamLeaseManager | None = getattr(request.app.state, "leases", None)
    limiter: SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    usage_store: UsageStore | None = getattr(request.app.state, "usage_store", None)

    if drain is not None and not await drain.enter():
        raise ServiceDegradedError("服务正在关闭，请稍后再试")

    lease_held = False
    breaker_permit: BreakerPermit | None = None

    try:
        if limiter is not None:
            with _tracer.start_as_current_span("rate.limit") as rate_span:
                decision = await limiter.check(user_id, request_id)
                rate_span.set_attribute("rate.limit.allowed", decision.allowed)
                rate_span.set_attribute("rate.limit.retry_after_s", decision.retry_after_s)
            if not decision.allowed:
                raise RateLimitedError(retry_after=decision.retry_after_s)

        # print("BREAKER:", breaker)
        # print("ALLOW:", await breaker.allow() if breaker is not None else "None")
        if breaker is not None:
            breaker_permit = await breaker.allow()
            if not breaker_permit.allowed:
                raise ServiceDegradedError("模型服务暂时不可用，请稍后重试")

        if leases is not None:
            with _tracer.start_as_current_span("sse.lease.acquire") as lease_span:
                lease_held = await leases.acquire(user_id)
                lease_span.set_attribute("sse.lease.acquired", lease_held)
            if not lease_held:
                raise TooManyStreamsError(retry_after=_LEASE_RETRY_AFTER_S)

        # 没有 Redis（例如单测直接装配 app）时退化为无状态：不落库、不做幂等
        redis = getattr(request.app.state, "redis", None)
        store: SessionStore | None = None
        if redis is not None:
            store = SessionStore(
                redis,
                user_id=user_id,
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
            usage_store=usage_store,
            max_context_tokens=settings.chat_context_tokens,
            is_disconnected=request.is_disconnected,
            breaker_permit=breaker_permit,
            leases=leases,
            drain=drain,
            user_id=user_id,
            root_span=root_span,
        )

        return EventSourceResponse(
            generator,
            ping=_HEARTBEAT_S,
            headers={
                "Cache-Control": "no-cache",
                # 双保险：即使 Nginx 没配 proxy_buffering off，也不缓冲
                "X-Accel-Buffering": "no",
            },
            # 生成器没启动/没执行 finally 时，后台任务兜底释放 permit
            background=(
                BackgroundTask(breaker_permit.release) if breaker_permit is not None else None
            ),
        )

    except BaseException:
        # 含 CancelledError：响应返回前任何退出都要归还 permit、租约与在途计数
        if breaker_permit is not None:
            await asyncio.shield(breaker_permit.release())
        if lease_held and leases is not None:
            await asyncio.shield(leases.release(user_id))
        if drain is not None:
            await asyncio.shield(drain.leave())
        raise
