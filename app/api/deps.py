# 文件：app/api/deps.py
"""接口层依赖。

职责：
    把 app.state 上的共享对象暴露成 FastAPI 依赖，方便测试替换；
    解析 Bearer JWT，得到可信的 user_id。

边界：
    不做业务逻辑；不在依赖里创建连接池；不信任 X-User-ID 等客户端头。

依赖：
    FastAPI 的 Request / HTTPBearer、app.core.security、app.llm.client、app.llm.usage_store。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from opentelemetry import trace

from app.core.config import Settings
from app.core.errors import ServiceDegradedError, UnauthenticatedError
from app.core.security import decode_access_token
from app.llm.client import DeepSeekClient
from app.llm.usage_store import UsageStore

# 新增 tracer 与 Bearer 方案
_tracer = trace.get_tracer(__name__)
# auto_error=False：缺 token 时不要让 FastAPI 自己返回 403 默认 JSON，
# 而是返回 None，由 get_current_user 抛统一错误结构（401）。
_bearer_scheme = HTTPBearer(auto_error=False)


def get_llm_client(request: Request) -> DeepSeekClient:
    """取出应用级的模型客户端。

    参数：
        request: 当前请求；从 request.app.state.llm_client 取。

    返回：
        DeepSeekClient 实例（进程内共享，带连接池）。

    异常：
        ServiceDegradedError: 应用启动时未初始化客户端（通常是生命周期没执行）。

    规则：
        测试里可以直接 `app.state.llm_client = FakeClient()` 替换，不需要起网络。
    """

    client: DeepSeekClient | None = getattr(request.app.state, "llm_client", None)
    if client is None:
        raise ServiceDegradedError("模型客户端未初始化")

    return client


# Bearer 鉴权依赖
async def get_current_user(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
) -> str:
    """校验 Bearer JWT 并返回用户标识。

    参数：
        request: 当前请求；从 request.app.state.settings 取验签配置。
        credentials: HTTPBearer 解析后的凭据；没有 Authorization 头时为 None。

    返回：
        JWT 的 sub，作为后续限流、租约、会话、用量的 user_id。

    异常：
        UnauthenticatedError: 没有令牌、scheme 不是 Bearer、令牌过期、签名无效或缺少 sub。

    副作用：
        写入 request.state.user_id；创建 auth.verify child span。
    """

    with _tracer.start_as_current_span("auth.verify") as span:
        if credentials is None or credentials.scheme.lower() != "bearer":
            span.set_attribute("auth.result", "missing")
            raise UnauthenticatedError("缺少 Bearer 访问令牌")

        settings: Settings = request.app.state.settings
        try:
            user_id = decode_access_token(settings, credentials.credentials)
        except UnauthenticatedError:
            span.set_attribute("auth.result", "invalid")
            raise

        # 只有在验签通过后才写 state；客户端传入的任何 user 头都不作为身份依据
        request.state.user_id = user_id
        span.set_attribute("auth.result", "ok")
        span.set_attribute("user.id", user_id)
        return user_id


# 用量仓库依赖
def get_usage_store(request: Request) -> UsageStore:
    """取出应用级的用量仓库。

    参数：
        request: 当前请求；从 request.app.state.usage_store 取。

    返回：
        UsageStore 实例。

    异常：
        ServiceDegradedError: 应用生命周期未初始化用量仓库时抛出。
    """

    store = getattr(request.app.state, "usage_store", None)
    if store is None or not isinstance(store, UsageStore):
        raise ServiceDegradedError("用量存储未初始化")

    return store
