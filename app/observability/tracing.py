# 文件：app/observability/tracing.py
"""OpenTelemetry 追踪接入。

职责：
    1) 构建 TracerProvider（资源属性、采样策略）；
    2) 通过 OTLP/HTTP 把 span 发送到 Langfuse；
    3) 给 FastAPI、httpx、Redis、SQLAlchemy 挂自动埋点。

边界：
    不做业务埋点（业务 span 由各模块自己开）；不写日志（trace_id 由 logging.py 读取）。

依赖：
    opentelemetry-sdk、opentelemetry-exporter-otlp-proto-http 及若干 instrumentation 包。
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from typing import Final
from urllib.parse import urlparse

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.redis import RedisInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import (
    Decision,
    ParentBased,
    Sampler,
    SamplingResult,
    TraceIdRatioBased,
)
from opentelemetry.trace import Link, SpanKind, TraceState
from opentelemetry.util.types import Attributes
from sqlalchemy.ext.asyncio import AsyncEngine

from app.core.config import AppEnv, Settings

# 健康检查每 15 秒一次。只排除根 span 会让子 span 变成孤立 trace，
# 所以在采样阶段就把整条 trace 丢掉（子 span 会通过 ParentBased 跟随这个决定）
_HEALTH_PATHS: Final[frozenset[str]] = frozenset({"/healthz", "/readyz"})

# 单次导出超时（秒）：导出失败只丢 trace，不能拖慢请求
_EXPORT_TIMEOUT_S = 10.0


def _request_path(attributes: Attributes, name: str) -> str:
    """从 span 属性里取请求路径，兼容新旧 HTTP 语义约定。

    参数：
        attributes: span 创建时的属性字典。
        name: span 名，形如 "GET /readyz"。

    返回：
        路径字符串（不含 query）；取不到时返回空字符串。

    规则：
        OTel 1.27+ 使用 url.path，旧版本使用 http.target；
        两套 key 都兼容，避免升级 instrumentation 后过滤规则静默失效。
    """

    if not attributes:
        return ""

    for key in ("http.target", "url.path"):
        value = attributes.get(key)
        if isinstance(value, str) and value:
            return value.split("?")[0]

    for key in ("http.url", "url.full"):
        value = attributes.get(key)
        if isinstance(value, str) and value:
            return urlparse(value).path

    # 最后退回 span 名：ASGI 埋点会生成 "GET /readyz" 这样的名字
    _, _, path = name.partition(" ")
    return path


class HealthAwareSampler(Sampler):
    """入口采样器：健康检查整条丢弃，其余交给内部采样器。

    为什么不在 FastAPIInstrumentor 里用 excluded_urls：
        excluded_urls 只是"不创建根 span"，但请求里的 SQL / Redis / httpx 子 span
        照常创建，且没有父节点，于是每条都成了独立 trace
        —— 一次探针就能在 Langfuse 里留下 4 条互不相干的记录。
        在入口把整条 trace 的采样决定设为 DROP，子 span 才会跟着一起被丢。
    """

    def __init__(self, root: Sampler) -> None:
        """保存内部采样器。

        参数：
            root: 真正决定采样率的采样器，通常是 ParentBased(TraceIdRatioBased(...))。
        """

        self._root = root

    def should_sample(
        self,
        parent_context: Context | None,
        trace_id: int,
        name: str,
        kind: SpanKind | None = None,
        attributes: Attributes | None = None,
        links: Sequence[Link] | None = None,
        trace_state: TraceState | None = None,
    ) -> SamplingResult:
        """对每个新建 span 做采样决定。

        参数：
            parent_context: 父上下文；根 span 为 None。
            trace_id: 本次链路的 trace_id。
            name: span 名，例如 "GET /readyz"。
            kind: span 类型：SERVER / CLIENT / INTERNAL。
            attributes: span 创建时的属性；ASGI 埋点会带 http.target。
            links: 关联的其他 span，原样透传。
            trace_state: W3C trace state，原样透传。

        返回：
            DROP（健康检查）或内部采样器的结果。

        规则：
            只看 SERVER span 的 http.target / http.url，避免误伤普通业务请求。
        """

        if (
            kind is SpanKind.SERVER
            and attributes is not None
            and _request_path(attributes, name) in _HEALTH_PATHS
        ):
            return SamplingResult(Decision.DROP)

        return self._root.should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )

    def get_description(self) -> str:
        """返回采样器描述，OTel 会把它打印进调试信息。"""

        return f"HealthAwareSampler({self._root.get_description()})"


def _auth_headers(settings: Settings) -> dict[str, str]:
    """构造 Langfuse OTLP 接口要求的 Basic Auth 头。

    参数：
        settings: 提供 langfuse_public_key / langfuse_secret_key。

    返回：
        {"Authorization": "Basic base64(public:secret)"}。

    规则：
        密钥为空时仍会生成头，只是上游会返回 401；是否启用由 OTEL_ENABLED 控制。
    """

    public_key = settings.langfuse_public_key.get_secret_value()
    secret_key = settings.langfuse_secret_key.get_secret_value()
    token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode("ascii")
    return {"Authorization": f"Basic {token}"}


def build_tracer_provider(settings: Settings) -> TracerProvider:
    """构建 TracerProvider 并挂上 OTLP 导出。

    参数：
        settings: 提供 endpoint / 采样率 / 服务名 / 密钥。

    返回：
        已配置 BatchSpanProcessor 的 TracerProvider。

    副作用：
        会创建后台导出线程；进程退出前必须调用 shutdown()，否则最后一批 span 可能丢失。
    """

    # Resource 描述"这些 span 是谁产生的"，Langfuse 用它做服务维度筛选
    resource = Resource.create(
        {
            "service.name": settings.otel_service_name,
            "deployment.environment": settings.app_env.value,
        }
    )

    # 先按比例采样，再用 ParentBased 保证父子一致；最外层套健康检查丢弃规则。
    # 顺序不能反：DROP 必须发生在根 span 上，子 span 才会跟随。
    sampler = HealthAwareSampler(
        root=ParentBased(root=TraceIdRatioBased(settings.otel_sample_ratio))
    )

    provider = TracerProvider(resource=resource, sampler=sampler)

    exporter = OTLPSpanExporter(
        endpoint=settings.otel_exporter_otlp_endpoint,
        headers=_auth_headers(settings),
        timeout=_EXPORT_TIMEOUT_S,
    )

    # Batch：攒一批再发，减少网络开销；进程退出时 shutdown() 会 flush
    provider.add_span_processor(BatchSpanProcessor(exporter))

    return provider


def setup_tracing(app: FastAPI, settings: Settings) -> TracerProvider | None:
    """初始化追踪，并给 FastAPI / httpx / Redis 挂自动埋点。

    参数：
        app: FastAPI 实例；必须在应用开始接收请求之前调用。
        settings: 应用配置。

    返回：
        配置好的 TracerProvider；未启用或 test 环境返回 None。

    副作用：
        修改全局 tracer provider 与若干库的全局埋点状态，进程内只应调用一次。
    """

    # test 环境不导出：单测不应该产生任何外网请求
    if not settings.otel_enabled or settings.app_env is AppEnv.TEST:
        return None

    provider = build_tracer_provider(settings)

    # 设为全局：业务代码里 trace.get_tracer(...) 才能拿到这个 provider
    trace.set_tracer_provider(provider)

    # instrument_app：给应用加一层 ASGI 中间件，每个请求生成一个 server span。
    # 这里不传 excluded_urls：根 span 必须存在，健康检查的丢弃交给采样器。
    FastAPIInstrumentor.instrument_app(
        app,
        tracer_provider=provider,
    )

    # 出站 HTTP（1.1 起调 DeepSeek）自动生成 client span
    HTTPXClientInstrumentor().instrument(tracer_provider=provider)  # type: ignore[no-untyped-call]

    # Redis 命令自动生成 span
    RedisInstrumentor().instrument(tracer_provider=provider)  # type: ignore[no-untyped-call]

    return provider


def instrument_sqlalchemy(provider: TracerProvider, engine: AsyncEngine) -> None:
    """给指定引擎挂 SQLAlchemy 埋点。

    参数：
        provider: setup_tracing 返回的 provider。
        engine: 应用共享的异步引擎；埋点挂在它的 sync_engine 上。

    返回：
        无。

    规则：
        必须在引擎创建之后调用；重复调用会重复埋点，所以只调用一次。
    """

    SQLAlchemyInstrumentor().instrument(  # type: ignore[no-untyped-call]
        engine=engine.sync_engine,
        tracer_provider=provider,
    )
