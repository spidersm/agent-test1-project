# 文件：tests/test_tracing.py
"""追踪相关的单元测试。

覆盖六件事：
1. OTLP 认证头是 Base64 的 Basic Auth；
2. 没有 span 时日志不写假 trace_id；
3. span 内写日志能拿到 32 位 trace_id 与 16 位 span_id；
4. 旧语义（http.target）的健康检查在入口被丢弃；
5. 新语义（url.path）的健康检查同样被丢弃；
6. 普通请求不受影响，仍按比例采样。
"""

from __future__ import annotations

import base64

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import Decision, ParentBased, TraceIdRatioBased
from opentelemetry.trace import SpanKind

from app.core.config import Settings
from app.core.logging import add_trace_context
from app.observability.tracing import HealthAwareSampler, _auth_headers


def _test_settings() -> Settings:
    """构造一份不读 .env 的测试配置。

    返回：
        app_env=test 的 Settings；test 环境不要求 DeepSeek Key。
    """

    return Settings(
        _env_file=None,
        app_env="test",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
    )


def test_auth_headers_are_basic() -> None:
    """Langfuse 用 Basic Auth 校验 OTLP 请求，格式必须是 base64(public:secret)。"""

    headers = _auth_headers(_test_settings())
    expected = base64.b64encode(b"pk-lf-test:sk-lf-test").decode("ascii")

    assert headers["Authorization"] == f"Basic {expected}"


def test_log_without_span_has_no_trace_id() -> None:
    """没有活动 span 时不应该写假的 trace_id。"""

    event = add_trace_context(None, "info", {})

    assert "trace_id" not in event


def test_log_inside_span_has_trace_id() -> None:
    """在 span 内写日志，必须带上 trace_id 与 span_id。"""

    # 单独建一个 provider，避免修改全局 tracer provider 影响其他用例
    tracer = TracerProvider().get_tracer(__name__)

    with tracer.start_as_current_span("demo.work"):
        event = add_trace_context(None, "info", {})

    assert len(event["trace_id"]) == 32
    assert len(event["span_id"]) == 16


def test_health_path_is_dropped() -> None:
    """健康检查必须在入口被整条丢弃，否则会留下孤立的子 span。"""

    sampler = HealthAwareSampler(ParentBased(root=TraceIdRatioBased(1.0)))
    result = sampler.should_sample(
        None,
        0x1234567890ABCDEF1234567890ABCDEF,
        "GET /readyz",
        kind=SpanKind.SERVER,
        attributes={"http.target": "/readyz"},
    )

    assert result.decision is Decision.DROP


def test_health_path_is_dropped_with_new_semconv() -> None:
    """新语义约定用 url.path，同样必须被丢弃。"""

    sampler = HealthAwareSampler(ParentBased(root=TraceIdRatioBased(1.0)))
    result = sampler.should_sample(
        None,
        0x1234567890ABCDEF1234567890ABCDEF,
        "GET /healthz",
        kind=SpanKind.SERVER,
        attributes={"url.path": "/healthz"},
    )

    assert result.decision is Decision.DROP


def test_normal_path_is_sampled() -> None:
    """普通请求不受健康检查规则影响，按内部采样器的结果走。"""

    sampler = HealthAwareSampler(ParentBased(root=TraceIdRatioBased(1.0)))
    result = sampler.should_sample(
        None,
        0x1234567890ABCDEF1234567890ABCDEF,
        "GET /",
        kind=SpanKind.SERVER,
        attributes={"http.target": "/"},
    )

    assert result.decision is Decision.RECORD_AND_SAMPLE
