# 文件：tests/test_auth.py
"""鉴权链路的测试。

覆盖五类：
1. PBKDF2 散列的往返与篡改；
2. JWT 的签发、验签与过期；
3. /auth/token 的成功与失败；
4. 没有 Bearer 的接口返回 401；
5. 客户端伪造 X-User-ID 不能绕过 JWT。

测试环境由 tests/conftest.py 注入 JWT_SECRET 与演示账号散列。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from tests.helpers import bearer_headers

from app.core.errors import UnauthenticatedError
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.main import create_app

_TEST_USERNAME = "demo"
_TEST_PASSWORD = "test-password"


def _chat_payload() -> dict[str, Any]:
    """构造合法的最小聊天请求体。"""

    return {
        "messages": [{"role": "user", "content": "你好"}],
    }


def test_password_hash_roundtrip_and_tamper() -> None:
    """正确密码通过，错误密码失败；散列里不出现明文。"""

    encoded = hash_password("correct-password", iterations=1000)

    assert verify_password("correct-password", encoded) is True
    assert verify_password("wrong-password", encoded) is False
    assert "correct-password" not in encoded
    # 篡改任何一个字符都不应通过
    assert (
        verify_password("correct-password", encoded[:-1] + ("B" if encoded[-1] == "A" else "A"))
        is False
    )


def test_jwt_roundtrip_and_expiry() -> None:
    """签发的 sub 能取回；带过期时间的旧令牌被拒绝。"""

    app = create_app()
    settings = app.state.settings

    issued = create_access_token(settings, subject=_TEST_USERNAME)
    assert decode_access_token(settings, issued.token) == _TEST_USERNAME
    assert issued.expires_in_s > 0

    old = create_access_token(
        settings,
        subject=_TEST_USERNAME,
        now=datetime.now(UTC) - timedelta(hours=2),
    )
    with pytest.raises(UnauthenticatedError):
        decode_access_token(settings, old.token)


async def test_token_endpoint_returns_jwt() -> None:
    """演示账号密码正确时返回 Bearer 令牌，并设置 no-store。"""

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/auth/token",
            json={"username": _TEST_USERNAME, "password": _TEST_PASSWORD},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["user_id"] == _TEST_USERNAME
    assert body["expires_in"] > 0
    assert response.headers["Cache-Control"] == "no-store"
    assert decode_access_token(app.state.settings, body["access_token"]) == _TEST_USERNAME


async def test_token_endpoint_rejects_bad_credentials() -> None:
    """用户名或密码错误统一返回 401，不区分具体原因。"""

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        bad_password = await client.post(
            "/auth/token",
            json={"username": _TEST_USERNAME, "password": "not-the-password"},
        )
        bad_user = await client.post(
            "/auth/token",
            json={"username": "root", "password": _TEST_PASSWORD},
        )

    for response in (bad_password, bad_user):
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_chat_requires_bearer_token() -> None:
    """没有 Authorization 头时，聊天接口必须先返回 401。"""

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/v1/chat/stream", json=_chat_payload())

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_x_user_id_header_is_not_trusted() -> None:
    """伪造 X-User-ID 不能替代 JWT。"""

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/stream",
            json=_chat_payload(),
            headers={"X-User-ID": "victim"},
        )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_expired_and_tampered_tokens_are_rejected() -> None:
    """过期或签名被篡改的 token 都不能进入路由。"""

    app = create_app()
    settings = app.state.settings
    expired = create_access_token(
        settings,
        subject=_TEST_USERNAME,
        now=datetime.now(UTC) - timedelta(hours=2),
    )
    tampered = create_access_token(settings, subject=_TEST_USERNAME)
    tampered_token = tampered.token[:-1] + ("x" if tampered.token[-1] != "x" else "y")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        expired_response = await client.post(
            "/v1/chat/stream",
            json=_chat_payload(),
            headers={"Authorization": f"Bearer {expired.token}"},
        )
        tampered_response = await client.post(
            "/v1/chat/stream",
            json=_chat_payload(),
            headers={"Authorization": f"Bearer {tampered_token}"},
        )

    assert expired_response.status_code == 401
    assert tampered_response.status_code == 401
    assert expired_response.json()["error"]["code"] == "UNAUTHENTICATED"
    assert tampered_response.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_valid_bearer_can_reach_chat_route() -> None:
    """有合法 token 时至少能通过鉴权阶段（本测试故意没有启动 Redis 与模型）。"""

    app = create_app()
    headers = bearer_headers(app)
    # 用一个假的 llm_client，避免走到真实网络；没有 Redis 时路由退化为无状态
    app.state.llm_client = None

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/chat/stream",
            json=_chat_payload(),
            headers=headers,
        )

    # get_llm_client 在路由体里抛 ServiceDegraded，说明已通过鉴权、不是 401
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "SERVICE_DEGRADED"
