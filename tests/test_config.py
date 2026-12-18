"""配置校验的单元测试。

覆盖五类真实会踩的坑：
1. 缺 Key 必须启动失败，并且要报出"缺哪一把"；
2. 生产环境三把 Key 必须齐全；
3. 生产环境必须给 MySQL 与 Redis 设置密码；
4. 生产环境必须配置 Langfuse 密钥；
5. JWT 密钥与演示账号密码散列必须配置，且 JWT 密钥不能过短；
6. 超时的三个数值必须满足大小关系；
7. 密钥不能出现在 repr / 日志里。
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from app.core.config import AppEnv, Settings

# 这里用测试用固定值；不依赖 .env，也不读取真实密钥
_AUTH = {
    "jwt_secret": "unit-test-jwt-secret-change-me-32bytes",
    "auth_demo_password_hash": (
        "pbkdf2_sha256:600000:ZGV2LXNhbHQtb25seS0x:3I8A2oJRwlrth2ch0kVSJt5bt4fJo0O7foi48GXOaUU="
    ),
}
_LANGFUSE = {
    "langfuse_public_key": "pk-lf-test",
    "langfuse_secret_key": "sk-lf-test",
}
_PROD_KEYS = {
    "deepseek_api_key_online": "sk-online",
    "deepseek_api_key_batch": "sk-batch",
    "deepseek_api_key_standby": "sk-standby",
}
_PROD_PASSWORDS = {
    "mysql_password": "db-pass",
    "redis_password": "redis-pass",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """清掉外部环境变量，保证每个用例只受自己传入的参数影响。"""

    prefixes = (
        "APP_",
        "DEEPSEEK_",
        "JWT_",
        "AUTH_",
        "RATE_LIMIT_",
        "BREAKER_",
        "MYSQL_",
        "REDIS_",
        "QDRANT_",
        "OTEL_",
        "LANGFUSE_",
    )
    for name in list(os.environ):
        if name.startswith(prefixes):
            monkeypatch.delenv(name, raising=False)
    yield


def test_dev_without_key_fails() -> None:
    """dev 环境没有 DeepSeek Key 时，必须在构造配置时就失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, app_env="dev", **_AUTH)

    assert "DEEPSEEK_API_KEY_DEV" in str(exc_info.value)


def test_test_env_allows_no_deepseek_key() -> None:
    """test 环境不要求 DeepSeek Key，避免 CI 依赖真实额度。"""

    settings = Settings(_env_file=None, app_env="test", **_AUTH)

    assert settings.app_env is AppEnv.TEST


def test_auth_settings_are_required() -> None:
    """JWT 密钥与演示账号密码散列都必须显式配置。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, app_env="test")

    assert "JWT_SECRET" in str(exc_info.value)


def test_jwt_secret_must_be_long_enough() -> None:
    """短密钥不允许启动，避免把人类口令当 HS256 密钥。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="test",
            jwt_secret="too-short",
            auth_demo_password_hash=_AUTH["auth_demo_password_hash"],
        )

    assert "JWT_SECRET" in str(exc_info.value)


def test_auth_password_hash_is_required() -> None:
    """缺密码散列时启动失败，而不是等到第一次登录才暴露。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="test",
            jwt_secret=_AUTH["jwt_secret"],
        )

    assert "AUTH_DEMO_PASSWORD_HASH" in str(exc_info.value)


def test_prod_requires_three_keys() -> None:
    """生产环境只给两把 DeepSeek Key 时，错误信息要指出缺的是 STANDBY。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            **_AUTH,
            **_LANGFUSE,
            **_PROD_PASSWORDS,
            deepseek_api_key_online="sk-online",
            deepseek_api_key_batch="sk-batch",
        )

    assert "DEEPSEEK_API_KEY_STANDBY" in str(exc_info.value)


def test_prod_with_all_keys_passes() -> None:
    """三把 DeepSeek Key 与所有必需配置齐全时生产配置可以构造成功。"""

    settings = Settings(
        _env_file=None,
        app_env="prod",
        **_AUTH,
        **_LANGFUSE,
        **_PROD_PASSWORDS,
        **_PROD_KEYS,
    )

    assert settings.is_prod


def test_prod_rejects_debug() -> None:
    """生产环境开调试必须被拦下。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            app_debug=True,
            **_AUTH,
            **_LANGFUSE,
            **_PROD_PASSWORDS,
            **_PROD_KEYS,
        )

    assert "APP_DEBUG" in str(exc_info.value)


def test_prod_requires_db_passwords() -> None:
    """生产环境缺 MySQL / Redis 密码时必须失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            **_AUTH,
            **_LANGFUSE,
            **_PROD_KEYS,
        )

    assert "MYSQL_PASSWORD" in str(exc_info.value)


def test_prod_requires_langfuse_keys() -> None:
    """生产环境开着 OTel 却没有 Langfuse 密钥时，必须启动失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            **_AUTH,
            **_PROD_PASSWORDS,
            **_PROD_KEYS,
        )

    assert "LANGFUSE_PUBLIC_KEY" in str(exc_info.value)


def test_timeout_order_is_enforced() -> None:
    """读超时小于连接超时属于配置错误。"""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="test",
            **_AUTH,
            deepseek_timeout_connect_s=10,
            deepseek_timeout_read_s=5,
        )


def test_secret_is_masked_in_repr() -> None:
    """密钥与密码散列都不应出现在 repr 里。"""

    settings = Settings(
        _env_file=None,
        app_env="dev",
        deepseek_api_key_dev="sk-very-secret",
        **_AUTH,
    )

    rendered = repr(settings)
    assert "sk-very-secret" not in rendered
    assert _AUTH["jwt_secret"] not in rendered
    assert _AUTH["auth_demo_password_hash"] not in rendered
