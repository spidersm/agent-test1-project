"""配置校验的单元测试。

覆盖五类真实会踩的坑：
1. 缺 Key 必须启动失败，并且要报出"缺哪一把"；
2. 生产环境三把 Key 必须齐全；
3. 生产环境必须给 MySQL 与 Redis 设置密码；
4. 生产环境必须配置 Langfuse 密钥；
5. 超时的三个数值必须满足大小关系；
6. 密钥不能出现在 repr / 日志里。
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from app.core.config import AppEnv, Settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """清掉外部环境变量，保证每个用例只受自己传入的参数影响。"""

    for name in list(os.environ):
        if name.startswith(("APP_", "DEEPSEEK_")):
            monkeypatch.delenv(name, raising=False)
    yield


def test_dev_without_key_fails() -> None:
    """dev 环境没有 Key 时，必须在构造配置时就失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, app_env="dev")

    assert "DEEPSEEK_API_KEY_DEV" in str(exc_info.value)


def test_test_env_needs_no_key() -> None:
    """test 环境不要求 Key，否则 CI 无法在无密钥的情况下跑单测。"""

    settings = Settings(_env_file=None, app_env="test")

    assert settings.app_env is AppEnv.TEST


def test_prod_requires_three_keys() -> None:
    """生产环境只给两把 Key 时，错误信息要指出缺的是 STANDBY。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            mysql_password="db-pass",
            redis_password="redis-pass",
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
            deepseek_api_key_online="sk-online",
            deepseek_api_key_batch="sk-batch",
        )

    assert "DEEPSEEK_API_KEY_STANDBY" in str(exc_info.value)


def test_prod_with_all_keys_passes() -> None:
    """三把齐全时生产配置可以构造成功。"""

    settings = Settings(
        _env_file=None,
        app_env="prod",
        mysql_password="db-pass",
        redis_password="redis-pass",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        deepseek_api_key_online="sk-online",
        deepseek_api_key_batch="sk-batch",
        deepseek_api_key_standby="sk-standby",
    )

    assert settings.is_prod


def test_prod_rejects_debug() -> None:
    """生产环境开调试必须被拦下。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            app_debug=True,
            mysql_password="db-pass",
            redis_password="redis-pass",
            langfuse_public_key="pk-lf-test",
            langfuse_secret_key="sk-lf-test",
            deepseek_api_key_online="sk-online",
            deepseek_api_key_batch="sk-batch",
            deepseek_api_key_standby="sk-standby",
        )

    assert "APP_DEBUG" in str(exc_info.value)


def test_prod_requires_db_passwords() -> None:
    """生产环境缺 MySQL / Redis 密码时必须失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            deepseek_api_key_online="sk-online",
            deepseek_api_key_batch="sk-batch",
            deepseek_api_key_standby="sk-standby",
        )

    assert "MYSQL_PASSWORD" in str(exc_info.value)


def test_prod_requires_langfuse_keys() -> None:
    """生产环境开着 OTel 却没有 Langfuse 密钥时，必须启动失败。"""

    with pytest.raises(ValidationError) as exc_info:
        Settings(
            _env_file=None,
            app_env="prod",
            mysql_password="db-pass",
            redis_password="redis-pass",
            deepseek_api_key_online="sk-online",
            deepseek_api_key_batch="sk-batch",
            deepseek_api_key_standby="sk-standby",
        )

    assert "LANGFUSE_PUBLIC_KEY" in str(exc_info.value)


def test_timeout_order_is_enforced() -> None:
    """读超时小于连接超时属于配置错误。"""

    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_env="test",
            deepseek_timeout_connect_s=10,
            deepseek_timeout_read_s=5,
        )


def test_secret_is_masked_in_repr() -> None:
    """密钥以 SecretStr 承载，打印配置对象时不能泄露明文。"""

    settings = Settings(_env_file=None, app_env="dev", deepseek_api_key_dev="sk-very-secret")

    assert "sk-very-secret" not in repr(settings)
