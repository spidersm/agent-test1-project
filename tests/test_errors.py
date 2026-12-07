"""统一错误响应的接口测试。

覆盖四件事：
1. 业务异常映射成对应状态码与错误码；
2. 未预期异常被兜底，且不泄露内部细节；
3. 参数校验错误统一成 400；
4. request_id 能透传、能拒绝非法值。
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from app.core.errors import InvalidArgumentError
from app.main import create_app


class EchoIn(BaseModel):
    """用于触发参数校验的请求体。"""

    question: str


def _build_app() -> FastAPI:
    """构造带测试专用路由的应用。

    返回：
        FastAPI 实例，已装配 0.2 的中间件、异常处理器与探针路由。

    规则：
        测试路由只在测试里注册，不进入生产代码。
    """

    app = create_app()

    @app.get("/_test/app-error")
    async def _raise_app_error() -> None:
        """抛出 400 业务异常，验证错误结构。"""

        raise InvalidArgumentError("问题不能为空")

    @app.get("/_test/crash")
    async def _crash() -> None:
        """抛出未捕获异常，验证兜底处理器。"""

        raise RuntimeError("内部细节不应出现在响应里")

    @app.post("/_test/echo")
    async def _echo(payload: EchoIn) -> EchoIn:
        """回显请求体，缺字段时触发参数校验错误。"""

        return payload

    return app


def test_app_error_shape() -> None:
    """业务异常：状态码、错误码、request_id 三者一致。"""

    with TestClient(_build_app()) as client:
        response = client.get("/_test/app-error")

    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "INVALID_ARGUMENT"
    assert body["retryable"] is False
    # 响应体里的 request_id 必须与响应头一致，否则前后端对不上
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_unhandled_error_is_masked() -> None:
    """未预期异常：只返回通用文案，不泄露内部信息。"""

    # raise_server_exceptions=False：让 TestClient 返回 500 响应，而不是把异常抛给测试
    with TestClient(_build_app(), raise_server_exceptions=False) as client:
        response = client.get("/_test/crash")

    assert response.status_code == 500
    body = response.json()["error"]
    assert body["code"] == "INTERNAL"
    assert "内部细节" not in response.text
    # 500 是绕过中间件、由最外层 ServerErrorMiddleware 生成的，
    # 必须由异常处理器自己带上请求 ID
    assert response.headers["X-Request-ID"].startswith("req_")


def test_validation_error_is_400() -> None:
    """参数校验错误：统一成 400，并给出字段级 details。"""

    with TestClient(_build_app()) as client:
        response = client.post("/_test/echo", json={})

    assert response.status_code == 400
    body = response.json()["error"]
    assert body["code"] == "INVALID_ARGUMENT"
    assert body["details"][0]["field"] == "body.question"


def test_unknown_route_is_unified() -> None:
    """访问不存在的路由：也是统一结构，不是框架默认的 {"detail": ...}。"""

    with TestClient(_build_app()) as client:
        response = client.get("/no-such-route")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


def test_request_id_is_echoed() -> None:
    """合法的客户端 request_id 必须原样透传，便于跨服务串联。"""

    with TestClient(_build_app()) as client:
        response = client.get("/", headers={"X-Request-ID": "req_abcdef123456"})

    assert response.headers["X-Request-ID"] == "req_abcdef123456"


def test_request_id_rejects_invalid_value() -> None:
    """非法 request_id 必须被丢弃并重新生成，防止日志注入。"""

    with TestClient(_build_app()) as client:
        response = client.get("/", headers={"X-Request-ID": "bad id!"})

    assert response.headers["X-Request-ID"] != "bad id!"
    assert response.headers["X-Request-ID"].startswith("req_")
