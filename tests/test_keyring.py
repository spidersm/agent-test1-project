# 文件：tests/test_keyring.py
"""Key 池的单元测试。

覆盖七件事：
1. 按用途取 Key；
2. 用途缺失时退回 standby；
3. 标记失效后自动切换；
4. 冷却到期后自动恢复；
5. 调用成功（mark_healthy）后立即恢复；
6. 人工 reset 后立即恢复；
7. 脱敏展示不泄露完整密钥。
"""

from __future__ import annotations

import pytest

from app.core.config import Settings
from app.core.errors import ServiceDegradedError
from app.llm.keyring import KeyPurpose, Keyring


def _settings(**overrides: object) -> Settings:
    """构造 test 环境配置，可覆盖任意字段。

    参数：
        overrides: 需要覆盖的配置字段。

    返回：
        Settings 实例；test 环境不强制要求 DeepSeek Key。
    """

    return Settings(_env_file=None, app_env="test", **overrides)  # type: ignore[arg-type]


def test_use_key_by_purpose() -> None:
    """online 用途应该拿到 online 的 Key。"""

    keyring = Keyring(
        _settings(
            deepseek_api_key_online="sk-online-1111",
            deepseek_api_key_standby="sk-standby-2222",
        )
    )

    assert keyring.get(KeyPurpose.ONLINE).secret == "sk-online-1111"


def test_fallback_to_standby() -> None:
    """online 未配置时退回 standby。"""

    keyring = Keyring(_settings(deepseek_api_key_standby="sk-standby-2222"))

    assert keyring.get(KeyPurpose.ONLINE).alias == "standby"


def test_invalidated_key_is_skipped() -> None:
    """标记失效后，下一次取 Key 必须换到 standby。"""

    keyring = Keyring(
        _settings(
            deepseek_api_key_online="sk-online-1111",
            deepseek_api_key_standby="sk-standby-2222",
        )
    )

    key = keyring.get(KeyPurpose.ONLINE)
    keyring.invalidate(key, reason="401")

    assert keyring.get(KeyPurpose.ONLINE).alias == "standby"


def test_cooldown_expiry_restores_key() -> None:
    """冷却到期后，同一把 Key 应该恢复可用，而不是被永久拉黑。"""

    keyring = Keyring(
        _settings(
            deepseek_api_key_online="sk-online-1111",
            deepseek_api_key_standby="sk-standby-2222",
        )
    )

    key = keyring.get(KeyPurpose.ONLINE)
    keyring.invalidate(key, reason="401", cooldown_s=0)

    assert keyring.get(KeyPurpose.ONLINE).alias == "online"


def test_mark_healthy_restores_key() -> None:
    """调用成功后立即清除冷却记录。"""

    keyring = Keyring(
        _settings(
            deepseek_api_key_online="sk-online-1111",
            deepseek_api_key_standby="sk-standby-2222",
        )
    )

    key = keyring.get(KeyPurpose.ONLINE)
    keyring.invalidate(key, reason="401", cooldown_s=3600)
    keyring.mark_healthy(key)

    assert keyring.get(KeyPurpose.ONLINE).alias == "online"


def test_reset_restores_key() -> None:
    """人工 reset 必须立即放行，不必等冷却。"""

    keyring = Keyring(
        _settings(
            deepseek_api_key_online="sk-online-1111",
            deepseek_api_key_standby="sk-standby-2222",
        )
    )

    key = keyring.get(KeyPurpose.ONLINE)
    keyring.invalidate(key, reason="401", cooldown_s=3600)
    keyring.reset("online")

    assert keyring.get(KeyPurpose.ONLINE).alias == "online"


def test_masked_hides_secret() -> None:
    """日志展示只能出现后 4 位。"""

    keyring = Keyring(_settings(deepseek_api_key_online="sk-online-9999"))
    key = keyring.get(KeyPurpose.ONLINE)

    assert key.masked == "online:****9999"
    assert "sk-online-9999" not in key.masked


def test_no_key_raises_service_degraded() -> None:
    """一把 Key 都没有时，必须抛统一异常而不是 KeyError。"""

    keyring = Keyring(_settings())

    with pytest.raises(ServiceDegradedError):
        keyring.get(KeyPurpose.ONLINE)
