# 文件：app/schemas/auth.py
"""鉴权接口的请求 / 响应模型。

职责：
    校验登录输入，定义令牌响应结构。

边界：
    不做密码校验（app.api.routes.auth 与 app.core.security 负责）；
    不把 token 写入日志。

依赖：
    仅 pydantic。
"""

from __future__ import annotations

from pydantic import BaseModel, Field, SecretStr


class TokenRequest(BaseModel):
    """登录请求。

    Attributes:
        username: 演示账号名，1–64 位。
        password: 明文密码，1–256 位；用 SecretStr 防止对象 repr 泄漏。
    """

    username: str = Field(min_length=1, max_length=64, description="演示账号名")
    password: SecretStr = Field(min_length=1, max_length=256, description="密码明文")


class TokenResponse(BaseModel):
    """登录响应。

    Attributes:
        access_token: 编码后的 JWT。
        token_type: 固定为 bearer，供前端拼接 Authorization 头。
        expires_in: 有效秒数。
        user_id: 本次签发给哪个用户。
    """

    access_token: str = Field(description="JWT 访问令牌")
    token_type: str = Field(default="bearer", description="令牌类型，固定为 bearer")
    expires_in: int = Field(gt=0, description="距离过期的秒数")
    user_id: str = Field(description="令牌对应的用户标识")
