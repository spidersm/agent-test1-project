# 文件：app/api/routes/auth.py
"""登录与访问令牌路由。

职责：
    校验演示账号的唯一一组用户名/密码，签发 JWT 访问令牌。

边界：
    不做用户注册、改密、refresh token、吊销名单；
    不做登录限流（本步只对聊天接口做 20 次/分钟），登录防爆破留到 6.2。

依赖：
    FastAPI、app.core.security、app.schemas.auth、app.core.errors。
"""

from __future__ import annotations

import asyncio
import hmac

from fastapi import APIRouter, Request, Response

from app.core.errors import UnauthenticatedError
from app.core.logging import get_logger
from app.core.security import create_access_token, verify_password
from app.schemas.auth import TokenRequest, TokenResponse

logger = get_logger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


# @router.post：注册 POST /auth/token；无鉴权依赖，用于换取 Bearer 令牌
@router.post("/token", response_model=TokenResponse, summary="换取访问令牌")
async def issue_token(
    payload: TokenRequest,
    request: Request,
    response: Response,
) -> TokenResponse:
    """校验账号密码并签发访问令牌。

    参数：
        payload: 登录请求，密码以 SecretStr 承载。
        request: 当前请求；从 request.app.state.settings 取鉴权配置。
        response: FastAPI 注入的响应对象；用于设置 Cache-Control。

    返回：
        TokenResponse，包含 access_token、token_type、expires_in、user_id。

    异常：
        UnauthenticatedError: 用户名或密码错误；统一 401，不区分是哪一个错。

    副作用：
        成功时写一条 auth_login_succeeded 日志（不含密码与完整令牌）；
        响应设置 Cache-Control: no-store，避免令牌被中间缓存。
    """

    settings = request.app.state.settings

    # 先做最耗时的 PBKDF2 校验，再比用户名：无论用户名是否存在，都跑同样的派生路径
    password_ok = await asyncio.to_thread(
        verify_password,
        payload.password.get_secret_value(),
        settings.auth_demo_password_hash.get_secret_value(),
    )
    username_ok = hmac.compare_digest(payload.username, settings.auth_demo_username)
    if not (password_ok and username_ok):
        # 具体失败原因只通过统一异常结构返回，不在这里重复打日志
        raise UnauthenticatedError("用户名或密码错误")

    access_token = create_access_token(settings, subject=payload.username)
    logger.info("auth_login_succeeded", user_id=payload.username)

    # 令牌不应被浏览器或代理缓存；避免 logout 后仍从缓存拿到 token
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"

    return TokenResponse(
        access_token=access_token.token,
        expires_in=access_token.expires_in_s,
        user_id=payload.username,
    )
