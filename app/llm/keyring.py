# 文件：app/llm/keyring.py
"""模型 Key 池。

职责：
    1) 从配置里装载五把 Key（dev / staging / online / batch / standby）；
    2) 按用途取 Key，缺失或冷却中时退回 standby；
    3) 记录冷却中的 Key，并在到期、调用成功或人工 reset 后恢复。

边界：
    不做轮换（那是运维动作）；不做配额统计（1.2 的 usage 表负责）。

依赖：
    app.core.config（密钥）、app.core.errors（统一异常）、app.core.logging。
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import StrEnum

from pydantic import SecretStr

from app.core.config import Settings
from app.core.errors import ServiceDegradedError
from app.core.logging import get_logger

logger = get_logger(__name__)

# 日志与错误里只保留 Key 的后 4 位，足够人工核对，又不会泄露
_TAIL_LENGTH = 4

# 失效后的默认冷却时间（秒）：到期自动允许重试，避免把"临时抖动"当成"永久拉黑"
_DEFAULT_COOLDOWN_S = 300.0


@dataclass(frozen=True)
class _BlockedKey:
    """一条"暂时不可用"的记录。

    Attributes:
        alias: Key 的用途名，用于日志与按别名恢复。
        until: 恢复时间点（time.monotonic 的读数）。
        reason: 触发原因，例如 "401"。
    """

    alias: str
    until: float
    reason: str


class KeyPurpose(StrEnum):
    """Key 的用途。与配置字段一一对应。"""

    DEV = "dev"
    STAGING = "staging"
    ONLINE = "online"
    BATCH = "batch"
    STANDBY = "standby"


@dataclass(frozen=True)
class ApiKey:
    """一把 Key 及其别名。

    Attributes:
        alias: 用途名，同时作为日志里的标识。
        secret: 完整密钥，只允许传给 SDK，不允许进日志。
    """

    alias: str
    secret: str

    @property
    def tail(self) -> str:
        """密钥后 4 位，用于日志核对。"""

        return self.secret[-_TAIL_LENGTH:]

    @property
    def masked(self) -> str:
        """脱敏展示，形如 online:****a1b2。"""

        return f"{self.alias}:****{self.tail}"


class Keyring:
    """按用途管理 Key，并记住哪些当前不可用。

    Attributes:
        _keys: 用途 -> Key；没配置的用途不在字典里。
        _blocked: 别名 -> 暂不可用记录（含恢复时间）。
        _lock: 保护 _blocked 的线程锁；HTTP 处理是协程，但脚本里可能有线程。
    """

    def __init__(self, settings: Settings) -> None:
        """从配置装载 Key。

        参数：
            settings: 应用配置，提供五个 deepseek_api_key_* 字段。

        返回：
            无。

        规则：
            空字符串与 None 都视为"该用途没有配置"。
        """

        candidates: list[tuple[KeyPurpose, SecretStr | None]] = [
            (KeyPurpose.DEV, settings.deepseek_api_key_dev),
            (KeyPurpose.STAGING, settings.deepseek_api_key_staging),
            (KeyPurpose.ONLINE, settings.deepseek_api_key_online),
            (KeyPurpose.BATCH, settings.deepseek_api_key_batch),
            (KeyPurpose.STANDBY, settings.deepseek_api_key_standby),
        ]

        self._keys: dict[KeyPurpose, ApiKey] = {}
        for purpose, raw in candidates:
            if raw is None:
                continue
            # SecretStr 在配置层已保证类型，这里只做"是否为空"的判断
            secret = raw.get_secret_value().strip()
            if secret:
                self._keys[purpose] = ApiKey(alias=purpose.value, secret=secret)

        self._blocked: dict[str, _BlockedKey] = {}
        self._lock = threading.Lock()

    def get(self, purpose: KeyPurpose) -> ApiKey:
        """按用途取一把可用的 Key。

        参数：
            purpose: 期望的用途，例如 ONLINE。

        返回：
            该用途的 Key；若未配置或已失效，退回 STANDBY。

        异常：
            ServiceDegradedError: 指定用途与 standby 都不可用时抛出。
        """

        for candidate in (purpose, KeyPurpose.STANDBY):
            key = self._keys.get(candidate)
            if key is None:
                continue
            # 冷却已到期的不再拦截，自动恢复可用
            if self._is_blocked(key, now=time.monotonic()):
                continue
            return key

        raise ServiceDegradedError(
            "没有可用的模型密钥，请检查 Key 配置",
            details={"purpose": purpose.value},
        )

    def _is_blocked(self, key: ApiKey, *, now: float) -> bool:
        """判断一把 Key 当前是否处于冷却期。

        参数：
            key: 待判断的 Key。
            now: 当前时间（time.monotonic 读数），由调用方传入便于测试。

        返回：
            仍在冷却期返回 True；否则返回 False，并顺手清掉过期记录。
        """

        entry = self._blocked.get(key.alias)
        if entry is None:
            return False

        if now < entry.until:
            return True

        # 到期即恢复，同时清理字典，避免长期运行后无限增长
        with self._lock:
            self._blocked.pop(key.alias, None)
        logger.info("llm_key_cooldown_expired", key_alias=key.alias, reason=entry.reason)
        return False

    def invalidate(self, key: ApiKey, *, reason: str, cooldown_s: float | None = None) -> None:
        """把一把 Key 标记为"冷却中"。

        参数：
            key: 被上游拒绝的 Key。
            reason: 失效原因，例如 "401" / "403"，只用于日志。
            cooldown_s: 冷却秒数；不传则用默认 300 秒，传 0 表示立即恢复。

        返回：
            无。

        副作用：
            冷却期内该别名不会被 get() 返回；日志里只出现别名与后 4 位。

        恢复方式（三条，按发生顺序）：
            1. 冷却到期：get() 发现过期会自动放行；
            2. 调用成功：client 会调用 mark_healthy() 立即清除记录；
            3. 人工重置：运维执行 reset() 立刻放行，不必重启进程。
        """

        cooldown = _DEFAULT_COOLDOWN_S if cooldown_s is None else max(cooldown_s, 0.0)
        until = time.monotonic() + cooldown

        with self._lock:
            self._blocked[key.alias] = _BlockedKey(alias=key.alias, until=until, reason=reason)

        logger.warning(
            "llm_key_invalidated",
            key_alias=key.alias,
            key_tail=key.tail,
            reason=reason,
            cooldown_s=cooldown,
        )

    def mark_healthy(self, key: ApiKey) -> None:
        """调用成功后清除该 Key 的冷却记录。

        参数：
            key: 刚刚调用成功的 Key。

        返回：
            无。

        规则：
            只有真正成功过才清除，避免"取消冷却"变成随意操作。
        """

        with self._lock:
            removed = self._blocked.pop(key.alias, None)

        if removed is not None:
            logger.info("llm_key_recovered", key_alias=key.alias, reason=removed.reason)

    def reset(self, alias: str | None = None) -> None:
        """人工解除冷却。

        参数：
            alias: 要恢复的 Key 别名，例如 "online"；不传表示恢复全部。

        返回：
            无。

        规则：
            只用于运维排障（例如确认密钥已修好、配额已充值），
            不要在业务代码里自动调用。
        """

        with self._lock:
            if alias is None:
                self._blocked.clear()
            else:
                self._blocked.pop(alias, None)

        logger.info("llm_key_reset", key_alias=alias or "all")

    def has_usable_key(self, purpose: KeyPurpose) -> bool:
        """判断某用途当前是否还有可用 Key（含 standby 兜底）。

        参数：
            purpose: 期望的用途。

        返回：
            有可用 Key 返回 True。
        """

        try:
            self.get(purpose)
        except ServiceDegradedError:
            return False
        return True
