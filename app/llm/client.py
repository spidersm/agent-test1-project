# 文件：app/llm/client.py
"""DeepSeek 客户端。

职责：
    1) 分层超时（连接 / 读 / 总）；
    2) 只对可重试错误做退避重试；
    3) 从 usage 提取 token 与缓存命中，算出成本；
    4) 401 时自动切到备用 Key；
    5) 提供非流式 chat() 与流式 stream_chat()；chat 支持 JSON 模式；
    6) 为流式调用创建 llm.chat generation span，读取 reasoning_content；
    7) 支持 Function Calling：透传 tools/tool_choice，并把响应里的 tool_calls 解析为 ToolCall。

边界：
    不做 prompt 拼装（prompts.py）；不做熔断（resilience/breaker）；不做 SSE 编码（stream.py）；
    非流式 chat() 的 generation 埋点留到后续步骤统一补，本步只补当前流式网关使用的路径。

依赖：
    openai SDK（兼容 DeepSeek）、opentelemetry-api、app.llm.*、app.core.*。
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any, cast

import httpx2
import openai
from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletion, ChatCompletionChunk, ChatCompletionMessageParam
from openai.types.completion_usage import CompletionUsage
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from app.core.config import Settings
from app.core.errors import (
    InsufficientBalanceError,
    InvalidArgumentError,
    ServiceDegradedError,
    UpstreamTimeoutError,
)
from app.core.logging import get_logger
from app.llm.keyring import ApiKey, KeyPurpose, Keyring
from app.llm.stream import StreamChunk
from app.llm.usage import TokenUsage, estimate_cost

logger = get_logger(__name__)

# 同一个 tracer 可以创建多个 span；provider 未初始化时是 no-op tracer
_tracer = trace.get_tracer(__name__)

# 退避参数：0.5s 起步，翻倍，最多 8s；再加 0–0.3s 抖动打散重试风暴
_RETRY_BASE_S = 0.5
_RETRY_MAX_S = 8.0
_RETRY_JITTER_S = 0.3


class FailureKind(StrEnum):
    """上游失败的内部归类。

    为什么要自己归类而不直接用 openai 的异常类型：
        SDK 的异常类型依赖它内部的 HTTP 库版本；把重试策略绑死在 SDK 类型上，
        换版本或换 HTTP 库就会连带改业务代码。归类之后，重试逻辑只认这几种 kind，
        测试也可以直接构造，不需要真的发 HTTP。
    """

    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server"
    CLIENT = "client"


class UpstreamFailureError(Exception):
    """SDK 异常的统一内部表示。

    Attributes:
        kind: 失败类别，决定重试还是换 Key。
        status: HTTP 状态码；连接类失败没有状态码，为 None。
        retry_after: 上游建议的等待秒数；没有该响应头时为 None。
    """

    def __init__(
        self,
        kind: FailureKind,
        *,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        """构造一个上游失败。

        参数：
            kind: 失败类别。
            status: HTTP 状态码，可选。
            retry_after: 上游建议的等待秒数，可选。
        """

        super().__init__(kind.value)
        self.kind = kind
        self.status = status
        self.retry_after = retry_after


@dataclass(frozen=True, slots=True)
class ToolCall:
    """模型请求执行的一次工具调用。

    Attributes:
        id: 上游为本次调用分配的 ID；回传工具结果时原样放进 tool_call_id。
        name: 工具名（对应请求里 tools[].function.name）。
        arguments_json: 参数的 JSON 字符串原文；工具层负责解析并二次校验。
    """

    id: str
    name: str
    arguments_json: str


@dataclass(frozen=True)
class ChatResult:
    """一次非流式调用的结果。

    Attributes:
        content: 模型返回的文本；无内容时为空字符串。
        model: 上游返回的模型名，用于查价。
        key_alias: 本次使用的 Key 别名，用于成本归因。
        usage: token 用量。
        cost_cny: 本次调用成本（人民币）。
        latency_ms: 从发起到拿到的总耗时（毫秒）。
        tool_calls: 模型请求执行的工具调用；普通文本回答或模型拒答时为空元组。
            有工具调用时 content 通常为空字符串。
    """

    content: str
    model: str
    key_alias: str
    usage: TokenUsage
    cost_cny: Decimal
    latency_ms: int
    tool_calls: tuple[ToolCall, ...] = ()


class DeepSeekClient:
    """DeepSeek 非流式客户端。

    一个进程建一个实例即可：内部持有 httpx 连接池，每次调用通过
    with_options 换 Key，不重建连接。
    """

    def __init__(self, settings: Settings, *, keyring: Keyring | None = None) -> None:
        """创建客户端。

        参数：
            settings: 应用配置，提供 base_url / model / 超时 / 重试次数。
            keyring: 可选注入，测试时可传入预置 Key 的 Keyring。

        副作用：
            构造 AsyncOpenAI 时会创建 httpx 连接池；进程退出前应调用 aclose()。
        """

        self._settings = settings
        self._keyring = keyring or Keyring(settings)

        self._client = AsyncOpenAI(
            # 这里的 key 只是占位：真实 key 每次请求由 keyring 提供
            api_key="placeholder",
            base_url=settings.deepseek_base_url,
            # 用 4 元组而不是 httpx.Timeout 实例：
            # 元组含义是 (connect, read, write, pool)，SDK 会用它自己的 httpx 转成 Timeout。
            # 直接传某个版本的 Timeout 实例，会在 SDK 依赖的 httpx 版本不同时报类型错误。
            timeout=httpx2.Timeout(
                connect=settings.deepseek_timeout_connect_s,
                read=settings.deepseek_timeout_read_s,
                write=settings.deepseek_timeout_read_s,
                pool=settings.deepseek_timeout_connect_s,
            ),
            # 重试由本类负责；SDK 若也重试会放大调用次数、干扰退避
            max_retries=0,
        )

    @property
    def keyring(self) -> Keyring:
        """暴露 Key 池，便于上层观察 Key 状态。"""

        return self._keyring

    async def aclose(self) -> None:
        """关闭底层连接池。

        返回：
            无。

        规则：
            进程退出或应用关闭时调用；之后再调用 chat 会失败。
        """

        await self._client.close()

    async def chat(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        purpose: KeyPurpose = KeyPurpose.ONLINE,
        temperature: float = 0.2,
        response_format: dict[str, str] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> ChatResult:
        """发一次非流式对话请求。

        参数：
            messages: OpenAI 格式的消息列表，至少包含一条 user 消息。
            purpose: 使用哪一类 Key；缺省用在线 Key。
            temperature: 采样温度，0–2；排障类场景用低温度。
            response_format: 可选，例如 {"type": "json_object"} 开启 JSON 模式。
            tools: 可选，function calling 的工具定义列表（registry.openai_tools() 的返回值）。
            tool_choice: 可选，"auto" / "none" / 指定工具名或对象，原样透传给上游。

        返回：
            ChatResult，包含内容、用量、成本、耗时、 Key 别名与 tool_calls（模型请求调用的工具）。

        异常：
            InvalidArgumentError: 上游返回 4xx（参数问题），不重试。
            InsufficientBalanceError: 上游返回 402，余额不足，不重试。
            UpstreamTimeoutError: 重试耗尽仍超时。
            ServiceDegradedError: 没有可用 Key，或重试耗尽仍失败。
        """

        attempts = self._settings.deepseek_max_retries + 1
        started = time.perf_counter()
        # 总预算：从进入 chat 开始计时，重试与等待都算在里面
        deadline = time.monotonic() + self._settings.deepseek_timeout_total_s
        last_error: Exception | None = None
        timed_out = False

        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                # 预算耗尽也属于超时，交给循环后的分支统一抛 UpstreamTimeoutError
                timed_out = True
                break

            # 每一轮都重新取 Key：401 之后 invalidate 会让下一轮拿到 standby
            key = self._keyring.get(purpose)

            try:
                # 不传工具时保持原调用形状：已有测试用假 _request 只接受前 4 个参数
                if tools is None and tool_choice is None:
                    request = self._request(key, messages, temperature, response_format)
                else:
                    request = self._request(
                        key,
                        messages,
                        temperature,
                        response_format,
                        tools=tools,
                        tool_choice=tool_choice,
                    )
                completion = await asyncio.wait_for(request, timeout=remaining)
            except TimeoutError as exc:
                # wait_for 到点：总预算耗尽，不再重试
                last_error = exc
                timed_out = True
                break
            except UpstreamFailureError as failure:
                if failure.kind is FailureKind.AUTH:
                    # 401/403：Key 不可用，换下一把；本次不计入退避
                    self._keyring.invalidate(key, reason="401")
                    last_error = failure
                    continue

                if failure.kind is FailureKind.CLIENT:
                    if failure.status == 402:
                        raise InsufficientBalanceError("模型额度不足，请联系管理员") from failure
                    # 其余 4xx 是请求本身的问题，重试没有意义，也不要把上游原文透给用户
                    logger.warning(
                        "llm_request_rejected",
                        status=failure.status,
                        key_alias=key.alias,
                    )
                    raise InvalidArgumentError("模型请求不合法，请检查输入") from failure

                # 超时 / 限流 / 连接中断 / 5xx：可重试
                if failure.kind is FailureKind.TIMEOUT:
                    timed_out = True
                last_error = failure
                await self._sleep_before_retry(
                    attempt,
                    retry_after=failure.retry_after,
                    budget_s=remaining,
                )
                continue

            # 成功即恢复：清掉该 Key 可能存在的冷却记录
            self._keyring.mark_healthy(key)
            return self._to_result(completion, key, started)

        if timed_out:
            raise UpstreamTimeoutError("模型响应超时，请稍后重试") from last_error
        raise ServiceDegradedError("模型服务暂时不可用，请稍后重试") from last_error

    async def stream_chat(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        *,
        purpose: KeyPurpose = KeyPurpose.ONLINE,
        temperature: float = 0.2,
    ) -> AsyncGenerator[StreamChunk, None]:
        """发一次流式对话请求。

        参数：
            messages: 消息列表。
            purpose: 使用哪一类 Key。
            temperature: 采样温度。

        返回：
            异步生成器，逐段产出 StreamChunk；最后一段可能带 usage 与模型/Key 元数据。

        异常：
            InvalidArgumentError / InsufficientBalanceError
             / UpstreamTimeoutError / ServiceDegradedError:
                只在"建立流"阶段抛出；一旦开始产出，就不再抛这些异常。

        规则：
            只有第一个 chunk 之前可以重试；已经开始产出后不再重试，
            因为客户端已经看到部分内容，重来会导致重复文本。
        """

        with _tracer.start_as_current_span("llm.chat") as span:
            _set_llm_request_attributes(
                span,
                messages,
                model=self._settings.deepseek_model,
                temperature=temperature,
            )
            stream, key = await self._open_stream(messages, purpose, temperature)
            span.set_attribute("key.alias", key.alias)
            completed = False
            usage: TokenUsage | None = None
            response_model = self._settings.deepseek_model
            content_parts: list[str] = []
            reasoning_chars = 0

            try:
                async for chunk in stream:
                    if chunk.usage is not None:
                        usage = _to_token_usage(chunk.usage)
                        if chunk.model:
                            response_model = chunk.model
                        yield StreamChunk(
                            usage=usage,
                            model=chunk.model,
                            key_alias=key.alias,
                        )

                    if not chunk.choices:
                        continue

                    choice = chunk.choices[0]
                    if chunk.model:
                        response_model = chunk.model
                    text = choice.delta.content or ""
                    reasoning = _reasoning_content(choice.delta)
                    if text:
                        content_parts.append(text)
                    if reasoning:
                        reasoning_chars += len(reasoning)
                    if text or reasoning or choice.finish_reason is not None:
                        yield StreamChunk(
                            delta=text,
                            reasoning=reasoning,
                            finish_reason=choice.finish_reason,
                            model=chunk.model,
                            key_alias=key.alias,
                        )

                completed = True
            finally:
                # 无论正常结束、异常还是被取消，都必须关闭上游流：
                # 否则模型会继续生成、继续计费，连接也会泄漏
                await stream.close()
                if completed:
                    self._keyring.mark_healthy(key)

            if completed:
                content = "".join(content_parts)
                cost = estimate_cost(response_model, usage) if usage is not None else None
                _set_llm_response_attributes(
                    span,
                    model=response_model,
                    key_alias=key.alias,
                    output=content,
                    usage=usage,
                    cost_cny=cost,
                    reasoning_chars=reasoning_chars,
                )
                span.set_status(Status(StatusCode.OK))

    async def _open_stream(
        self,
        messages: Sequence[ChatCompletionMessageParam],
        purpose: KeyPurpose,
        temperature: float,
    ) -> tuple[AsyncStream[ChatCompletionChunk], ApiKey]:
        """建立流（不含读取），失败时按与非流式相同的策略重试。

        参数：
            messages: 消息列表。
            purpose: 使用哪一类 Key。
            temperature: 采样温度。

        返回：
            (上游流, 本次使用的 Key)。

        异常：
            与 chat() 一致：重试耗尽后抛 UpstreamTimeoutError / ServiceDegradedError。

        规则：
            重试只覆盖"建流"这一步；已经开始读 chunk 之后不能再换 Key 重来。
        """

        attempts = self._settings.deepseek_max_retries + 1
        # 单调始终值(不会倒退的时钟)为基准
        deadline = time.monotonic() + self._settings.deepseek_timeout_total_s
        last_error: Exception | None = None
        timed_out = False

        for attempt in range(attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break

            key = self._keyring.get(purpose)

            try:
                stream = await asyncio.wait_for(
                    self._create_stream(key, messages, temperature),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                last_error = exc
                timed_out = True
                break
            except UpstreamFailureError as failure:
                if failure.kind is FailureKind.AUTH:
                    self._keyring.invalidate(key, reason="401")
                    last_error = failure
                    continue

                if failure.kind is FailureKind.CLIENT:
                    if failure.status == 402:
                        raise InsufficientBalanceError("模型额度不足，请联系管理员") from failure
                    logger.warning(
                        "llm_stream_rejected",
                        status=failure.status,
                        key_alias=key.alias,
                    )
                    raise InvalidArgumentError("模型请求不合法，请检查输入") from failure

                if failure.kind is FailureKind.TIMEOUT:
                    timed_out = True
                last_error = failure
                await self._sleep_before_retry(
                    attempt,
                    retry_after=failure.retry_after,
                    budget_s=remaining,
                )
                continue

            return stream, key

        if timed_out:
            raise UpstreamTimeoutError("模型响应超时，请稍后重试") from last_error
        raise ServiceDegradedError("模型服务暂时不可用，请稍后重试") from last_error

    async def _request(
        self,
        key: ApiKey,
        messages: Sequence[ChatCompletionMessageParam],
        temperature: float,
        response_format: dict[str, str] | None = None,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> ChatCompletion:
        """用指定 Key 发一次非流式请求（不含重试）。

        参数：
            key: 本次使用的 Key。
            messages: 消息列表。
            temperature: 采样温度。
            response_format: 可选的响应格式，例如 {"type": "json_object"}。
            tools: 可选的工具定义列表；None 表示普通对话。
            tool_choice: 可选的工具选择策略，原样透传给上游。

        返回：
            OpenAI 兼容的 ChatCompletion 对象。

        副作用：
            发起一次 HTTP 请求；SDK 的异常统一包装成 UpstreamFailureError，由 chat() 按类别处理。
        """
        # with_options：复用连接池，只替换鉴权头
        client = self._client.with_options(api_key=key.secret)

        kwargs: dict[str, Any] = {
            "model": self._settings.deepseek_model,
            "messages": list(messages),
            "temperature": temperature,
        }
        if response_format is not None:
            # JSON 模式：让上游保证输出是合法 JSON 对象，字段仍由 Pydantic 校验
            kwargs["response_format"] = response_format
        if tools is not None:
            kwargs["tools"] = list(tools)
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        try:
            # 可选参数是按需拼进 kwargs 的，SDK 的重载类型无法静态描述，交给运行时校验
            return cast(ChatCompletion, await client.chat.completions.create(**cast("Any", kwargs)))
        except openai.AuthenticationError as exc:
            raise UpstreamFailureError(FailureKind.AUTH, status=401) from exc
        except openai.RateLimitError as exc:
            raise UpstreamFailureError(
                FailureKind.RATE_LIMIT,
                status=429,
                retry_after=_retry_after_seconds(exc),
            ) from exc
        except openai.APITimeoutError as exc:
            raise UpstreamFailureError(FailureKind.TIMEOUT) from exc
        except openai.APIConnectionError as exc:
            raise UpstreamFailureError(FailureKind.CONNECTION) from exc
        except openai.APIStatusError as exc:
            # 5xx 归为服务端故障（可重试），其余 4xx 归为请求错误（不可重试）
            kind = FailureKind.SERVER if exc.status_code >= 500 else FailureKind.CLIENT
            raise UpstreamFailureError(kind, status=exc.status_code) from exc

    async def _create_stream(
        self,
        key: ApiKey,
        messages: Sequence[ChatCompletionMessageParam],
        temperature: float,
    ) -> AsyncStream[ChatCompletionChunk]:
        """用指定 Key 建立流（不含读取）。

        参数：
            key: 本次使用的 Key。
            messages: 消息列表。
            temperature: 采样温度。

        返回：
            SDK 的异步流对象；必须由调用方 close()。

        规则：
            异常映射与 _request 保持一致，避免两套分类逻辑。
        """

        client = self._client.with_options(api_key=key.secret)

        try:
            return await client.chat.completions.create(
                model=self._settings.deepseek_model,
                messages=list(messages),
                temperature=temperature,
                stream=True,
                # 让上游在最后一个块里带上 usage；不传的话拿不到 token 数
                stream_options={"include_usage": True},
            )
        except openai.AuthenticationError as exc:
            raise UpstreamFailureError(FailureKind.AUTH, status=401) from exc
        except openai.RateLimitError as exc:
            raise UpstreamFailureError(
                FailureKind.RATE_LIMIT,
                status=429,
                retry_after=_retry_after_seconds(exc),
            ) from exc
        except openai.APITimeoutError as exc:
            raise UpstreamFailureError(FailureKind.TIMEOUT) from exc
        except openai.APIConnectionError as exc:
            raise UpstreamFailureError(FailureKind.CONNECTION) from exc
        except openai.APIStatusError as exc:
            kind = FailureKind.SERVER if exc.status_code >= 500 else FailureKind.CLIENT
            raise UpstreamFailureError(kind, status=exc.status_code) from exc

    async def _sleep_before_retry(
        self,
        attempt: int,
        *,
        retry_after: float | None,
        budget_s: float,
    ) -> None:
        """按退避策略等待后再重试。

        参数：
            attempt: 第几次尝试（从 0 开始）。
            retry_after: 上游建议的等待秒数；没有则为 None。
            budget_s: 本次调用剩余的总预算（秒）；等待时间不能超过它。

        返回：
            无。

        规则：
            优先用上游给的 Retry-After；没有就用指数退避 + 抖动；
            最后再与剩余预算取最小值，避免"睡过头"导致总超时形同虚设。
        """

        delay = min(_RETRY_BASE_S * (2**attempt), _RETRY_MAX_S)
        delay += random.uniform(0, _RETRY_JITTER_S)

        if retry_after is not None:
            delay = min(retry_after, _RETRY_MAX_S)

        # 预算见底时不再睡，让下一轮循环里的 deadline 判断直接结束
        delay = max(min(delay, budget_s), 0.0)

        logger.info("llm_retry", attempt=attempt + 1, delay_s=round(delay, 3))
        await asyncio.sleep(delay)

    def _to_result(self, completion: ChatCompletion, key: ApiKey, started: float) -> ChatResult:
        """把 SDK 响应转成业务结果。

        参数：
            completion: 上游返回的 ChatCompletion。
            key: 本次使用的 Key。
            started: 发起时刻（time.perf_counter 的读数）。

        返回：
            ChatResult。

        异常：
            ServiceDegradedError: 上游返回空 choices 时抛出。
        """

        if not completion.choices:
            raise ServiceDegradedError("模型返回为空")

        message = completion.choices[0].message
        content = message.content or ""
        # 工具调用与文本可能同时存在；没有工具调用时 _to_tool_calls 返回空元组
        tool_calls = _to_tool_calls(message.tool_calls)
        usage = _to_token_usage(completion.usage)
        cost = estimate_cost(completion.model, usage)

        return ChatResult(
            content=content,
            model=completion.model,
            key_alias=key.alias,
            usage=usage,
            cost_cny=cost,
            latency_ms=int((time.perf_counter() - started) * 1000),
            tool_calls=tool_calls,
        )


def _to_tool_calls(raw_calls: Sequence[object] | None) -> tuple[ToolCall, ...]:
    """把 SDK 响应里的 tool_calls 转成项目的 ToolCall 元组。

    参数：
        raw_calls: completion.choices[0].message.tool_calls；没有工具调用时为 None。

    返回：
        ToolCall 元组；没有工具调用时为空元组，类型不是 function 的调用被跳过。

    异常：
        无；字段缺失时用空串兜底，不因为上游多返回字段而整体失败。

    作用：
        只接受 type=function 的调用（上游可能新增自定义工具调用类型）；
        用 model_dump 取字段，避免 SDK 联合类型收窄随版本变化失效。
    """
    # [新增 L692-L708] 新增工具调用解析函数(2/2) --modifies
    if not raw_calls:
        return ()
    calls: list[ToolCall] = []
    for item in raw_calls:
        data = cast("Any", item).model_dump()
        if data.get("type") != "function":
            continue
        function = data.get("function") or {}
        calls.append(
            ToolCall(
                id=str(data.get("id", "")),
                name=str(function.get("name", "")),
                arguments_json=str(function.get("arguments", "")),
            )
        )
    return tuple(calls)


# 新增流式生成埋点辅助函数
def _set_llm_request_attributes(
    span: Span,
    messages: Sequence[ChatCompletionMessageParam],
    *,
    model: str,
    temperature: float,
) -> None:
    """写入 generation span 的请求属性。

    参数：
        span: 当前 llm.chat span。
        messages: 发给模型的完整消息（含 system 与历史）。
        model: 请求的模型名。
        temperature: 采样温度。

    返回：
        无。

    副作用：
        直接修改 span 属性；不修改请求本身。

    规则：
        input 保存完整消息数组；Langfuse 用 langfuse.observation.input 展示生成入参。
    """

    span.set_attribute("langfuse.observation.type", "generation")
    span.set_attribute("gen_ai.system", "deepseek")
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.request.temperature", temperature)
    span.set_attribute(
        "langfuse.observation.input",
        json.dumps(list(messages), ensure_ascii=False, separators=(",", ":"), default=str),
    )


def _set_llm_response_attributes(
    span: Span,
    *,
    model: str,
    key_alias: str,
    output: str,
    usage: TokenUsage | None,
    cost_cny: Decimal | None,
    reasoning_chars: int,
) -> None:
    """写入 generation span 的响应属性。

    参数：
        span: 当前 llm.chat span。
        model: 上游实际返回的模型名。
        key_alias: 本次使用的 Key 别名。
        output: 最终正文（不包含思考文本）。
        usage: token 用量；上游没有返回时为 None。
        cost_cny: 人民币成本；没有 usage 时为 None。
        reasoning_chars: 思考文本字符数。

    返回：
        无。

    副作用：
        直接修改 span 属性，不落库；成本落库由 usage_store 完成。
    """

    span.set_attribute("langfuse.observation.output", output)
    span.set_attribute("langfuse.observation.model.name", model)
    span.set_attribute("gen_ai.response.model", model)
    span.set_attribute("key.alias", key_alias)
    span.set_attribute("llm.reasoning_chars", reasoning_chars)

    if usage is not None:
        span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", usage.completion_tokens)
        span.set_attribute("cache.hit_tokens", usage.cache_hit_tokens)
        if cost_cny is not None:
            span.set_attribute("cost.cny", str(cost_cny))


def _reasoning_content(delta: object) -> str:
    """读取 DeepSeek 流式 delta 中的 reasoning_content 扩展字段。

    参数:
        delta: OpenAI SDK 的 delta 对象；DeepSeek 可能把思考文本放在扩展字段中。

    返回：
        思考文本；字段不存在或类型不对时返回空字符串。

    规则：
        先看 model_extra（SDK 允许额外字段时），再退回 getattr；
        不因为可选字段缺失而让整个流失败。
    """

    extra = getattr(delta, "model_extra", None)
    if isinstance(extra, dict):
        value = extra.get("reasoning_content")
        if isinstance(value, str):
            return value

    value = getattr(delta, "reasoning_content", None)
    return value if isinstance(value, str) else ""


def _to_token_usage(usage: CompletionUsage | None) -> TokenUsage:
    """把 SDK 的 usage 转成项目内的 TokenUsage。

    参数：
        usage: SDK 返回的用量；可能为 None。

    返回：
        TokenUsage；缺失时全部按 0 处理。

    规则：
        DeepSeek 的缓存命中数不在标准字段里：先看 model_extra（SDK 允许额外字段时），
        再退回 getattr（字段被提升为属性时）；两处都没有就按 0 计，
        宁可少算成本也不要因为一个可选字段报错。
    """

    if usage is None:
        return TokenUsage(prompt_tokens=0, completion_tokens=0)

    extra = usage.model_extra or {}
    cache_hit = extra.get("prompt_cache_hit_tokens", getattr(usage, "prompt_cache_hit_tokens", 0))

    return TokenUsage(
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        cache_hit_tokens=cache_hit if isinstance(cache_hit, int) else 0,
    )


def _retry_after_seconds(exc: Exception) -> float | None:
    """从异常响应里读 Retry-After。

    参数：
        exc: openai 的 APIStatusError 或连接异常。

    返回：
        秒数；没有该响应头时返回 None。

    规则：
        只接受数字形式；HTTP-date 形式不解析（DeepSeek 不发这种）。
    """

    response = getattr(exc, "response", None)
    if response is None:
        return None

    raw = response.headers.get("retry-after")
    if raw is None:
        return None

    try:
        return float(raw)
    except ValueError:
        return None
