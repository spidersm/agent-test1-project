# 文件：app/core/security.py
"""密码散列与 JWT 访问令牌。

职责：
    1) 生成与校验 PBKDF2-HMAC-SHA256 密码散列；
    2) 签发与校验 HS256 JWT，校验 exp / iss / aud，并返回 subject。

边界：
    不做用户注册、改密、refresh token、吊销名单；不依赖 FastAPI；
    失败时抛 app.core.errors.UnauthenticatedError，由上层 API 统一转成 401。

依赖：
    标准库 hashlib / hmac / base64 / secrets / datetime、PyJWT、app.core.config/errors。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt

from app.core.config import Settings
from app.core.errors import UnauthenticatedError

# 散列格式：pbkdf2_sha256:<迭代次数>:<盐的 base64>:<派生密钥的 base64>
_PASSWORD_SCHEME = "pbkdf2_sha256"
_HASH_SEPARATOR = ":"
_SALT_BYTES = 16
_DERIVED_KEY_BYTES = 32
# 迭代次数取 OWASP 对 PBKDF2-HMAC-SHA256 的推荐档位；调高会线性增加登录耗时
_DEFAULT_ITERATIONS = 600_000
# jti 只需要低碰撞概率，16 字节随机数足够；它不参与密码学安全计算
_JTI_BYTES = 16


@dataclass(frozen=True)
class AccessToken:
    """一次 JWT 签发结果。

    Attributes:
        token: 编码后的 JWT 字符串。
        expires_in_s: 距离过期的秒数，便于写进响应体。
        expires_at: 过期时刻（UTC，带时区）。
    """

    token: str
    expires_in_s: int
    expires_at: datetime


def hash_password(
    password: str,
    *,
    salt: bytes | None = None,
    iterations: int = _DEFAULT_ITERATIONS,
) -> str:
    """生成 PBKDF2-HMAC-SHA256 密码散列。

    参数：
        password: 明文密码，不能为空。
        salt: 盐；测试需要确定性结果时传入，生产不传，由函数随机生成。
        iterations: 迭代次数，必须大于 0。

    返回：
        形如 pbkdf2_sha256:<次数>:<盐 b64>:<密钥 b64> 的字符串。

    异常：
        ValueError: password 为空或 iterations <= 0 时抛出，避免生成弱配置。

    副作用：
        无；不写入数据库，不打印密码。
    """

    if not password:
        raise ValueError("password 不能为空")
    if iterations <= 0:
        raise ValueError("iterations 必须大于 0")

    actual_salt = salt if salt is not None else secrets.token_bytes(_SALT_BYTES)
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt,
        iterations,
        dklen=_DERIVED_KEY_BYTES,
    )
    return _HASH_SEPARATOR.join(
        (
            _PASSWORD_SCHEME,
            str(iterations),
            base64.b64encode(actual_salt).decode("ascii"),
            base64.b64encode(derived).decode("ascii"),
        )
    )


def verify_password(password: str, encoded: str) -> bool:
    """校验明文密码是否匹配已保存的散列。

    参数：
        password: 候选密码。
        encoded: .env 中保存的 PBKDF2 散列字符串。

    返回：
        匹配返回 True；格式错误、参数错误或密码不匹配返回 False。

    副作用：
        无。使用 hmac.compare_digest 做常量时间比较，避免按字节耗时泄漏。

    规则：
        散列格式损坏时返回 False 而不是抛异常：登录接口只暴露"用户名或密码错误"，
        不把配置细节写进响应。
    """

    try:
        scheme, iterations_text, salt_text, hash_text = encoded.split(_HASH_SEPARATOR, 3)
    except ValueError:
        return False

    if scheme != _PASSWORD_SCHEME:
        return False

    try:
        iterations = int(iterations_text)
        if iterations <= 0:
            return False
        salt = base64.b64decode(salt_text, validate=True)
        expected = base64.b64decode(hash_text, validate=True)
    except (ValueError, binascii.Error):
        return False

    if not salt or not expected:
        return False

    actual = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
        dklen=len(expected),
    )
    return hmac.compare_digest(actual, expected)


def create_access_token(
    settings: Settings,
    *,
    subject: str,
    now: datetime | None = None,
    expires_delta: timedelta | None = None,
) -> AccessToken:
    """签发一个访问令牌。

    参数：
        settings: 提供 jwt_secret / jwt_algorithm / jwt_issuer / jwt_audience / TTL。
        subject: 用户标识（本步是演示用户名），将写入 sub；不能为空。
        now: 签发时刻（UTC，带时区）；测试可注入过去时间，生产不传。
        expires_delta: 覆盖默认有效期；必须是正时长。

    返回：
        AccessToken，包含编码后的 token、有效秒数与过期时刻。

    异常：
        ValueError: subject 为空、now 不带时区、或有效期为非正时抛出。

    副作用：
        无；只做内存中的签名。
    """

    if not subject:
        raise ValueError("subject 不能为空")

    issued_at = now if now is not None else datetime.now(UTC)
    if issued_at.tzinfo is None:
        raise ValueError("now 必须带时区")

    lifetime = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=settings.jwt_access_ttl_minutes)
    )
    if lifetime <= timedelta(0):
        raise ValueError("令牌有效期必须大于 0")

    expires_at = issued_at + lifetime
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(issued_at.timestamp()),
        "exp": int(expires_at.timestamp()),
        "iss": settings.jwt_issuer,
        "aud": settings.jwt_audience,
        "jti": secrets.token_hex(_JTI_BYTES),
    }
    token = jwt.encode(
        payload,
        settings.jwt_secret.get_secret_value(),
        algorithm=settings.jwt_algorithm,
    )
    return AccessToken(
        token=token,
        expires_in_s=int(lifetime.total_seconds()),
        expires_at=expires_at,
    )


def decode_access_token(settings: Settings, token: str) -> str:
    """校验访问令牌并返回用户标识。

    参数：
        settings: 提供 jwt_secret / 算法 / issuer / audience。
        token: 客户端 Bearer 头里的原始 JWT 字符串。

    返回：
        通过验签且未过期的 subject。

    异常：
        UnauthenticatedError: 令牌过期、签名无效、issuer/audience 不匹配或缺少 sub。

    副作用：
        无；不访问数据库，不记录完整 token。
    """

    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.jwt_secret.get_secret_value(),
            algorithms=[settings.jwt_algorithm],
            audience=settings.jwt_audience,
            issuer=settings.jwt_issuer,
            options={"require": ["exp", "iat", "sub"]},
        )
    except jwt.ExpiredSignatureError as exc:
        # 过期与"无效"分开提示，方便前端区分"重新登录"还是"令牌损坏"
        raise UnauthenticatedError("访问令牌已过期，请重新登录") from exc
    except jwt.InvalidTokenError as exc:
        # 不把底层原因（签名、aud、iss）写进响应，避免给攻击者反馈
        raise UnauthenticatedError("访问令牌无效") from exc

    subject = payload.get("sub")
    if not isinstance(subject, str) or not subject:
        raise UnauthenticatedError("访问令牌缺少用户信息")
    return subject
