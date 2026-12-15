# 文件：app/resilience/breaker.py
"""熔断器。

职责：
    统计窗口内的失败次数，达到阈值后快速失败；冷却后半开探测，恢复或再打开。

边界：
    状态在进程内存里，多实例之间不共享（5.4 再接 Redis/网格）；
    不做重试（重试在 client 内部，熔断解决的是"持续故障"）。

依赖：
    仅标准库 asyncio / time / collections。
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum

from app.core.logging import get_logger

logger = get_logger(__name__)


class BreakerState(StrEnum):
    """熔断器状态。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """三态熔断器。

    Attributes:
        _failures: 窗口内的失败时间戳。
        _state: 当前状态。
        _opened_at: 最近一次打开的时间。
        _half_open_success: 半开状态下连续成功次数。
        _lock: 保护状态与窗口的异步锁。
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 10,
        window_s: float = 20.0,
        open_s: float = 30.0,
        half_open_probes: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """创建熔断器。

        参数：
            failure_threshold: 窗口内失败多少次后打开。
            window_s: 统计窗口长度（秒）。
            open_s: 打开后多久进入半开（秒）。
            half_open_probes: 半开状态下连续成功多少次才闭合。
            clock: 时间源，测试时可注入假时钟。
        """

        self._threshold = failure_threshold
        self._window_s = window_s
        self._open_s = open_s
        self._probes = half_open_probes
        self._clock = clock

        self._failures: deque[float] = deque()
        self._state = BreakerState.CLOSED
        self._opened_at = 0.0
        self._half_open_success = 0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> BreakerState:
        """当前状态（只读快照）。"""

        return self._state

    async def allow(self) -> bool:
        """判断本次调用是否放行。

        返回：
            True 表示可以调用上游；False 表示熔断打开，应直接降级。

        规则：
            - CLOSED：放行；
            - OPEN：冷却未到则拒绝，冷却到了转 HALF_OPEN 并放行一次探测；
            - HALF_OPEN：继续放行探测。
        """

        async with self._lock:
            now = self._clock()

            if self._state is BreakerState.OPEN:
                if now - self._opened_at < self._open_s:
                    logger.debug(
                        "breaker_rejected",
                        retry_after_s=round(self._open_s - (now - self._opened_at), 3),
                    )
                    return False
                self._state = BreakerState.HALF_OPEN
                self._half_open_success = 0
                logger.info("breaker_half_open", open_s=self._open_s)
                return True

            return True

    async def record_success(self) -> None:
        """记录一次成功。

        返回：
            无。

        规则：
            半开状态下连续成功达到探测数才闭合；闭合状态不清空窗口，
            保留最近的失败用于观察趋势。
        """

        async with self._lock:
            if self._state is not BreakerState.HALF_OPEN:
                return

            self._half_open_success += 1
            if self._half_open_success >= self._probes:
                self._state = BreakerState.CLOSED
                self._failures.clear()
                logger.info("breaker_closed", probes=self._probes)

    async def record_failure(self) -> None:
        """记录一次失败。

        返回：
            无。

        规则：
            半开状态下失败 → 立刻重新打开；
            已打开状态下的失败直接忽略，不延长冷却时间；
            闭合状态下把失败时间戳放进窗口，达到阈值 → 打开。
        """

        async with self._lock:
            now = self._clock()

            if self._state is BreakerState.OPEN:
                # 熔断打开期间的在途请求失败，不能重置冷却起点
                return

            if self._state is BreakerState.HALF_OPEN:
                self._state = BreakerState.OPEN
                self._opened_at = now
                logger.warning("breaker_opened", reason="half_open_failure", open_s=self._open_s)
                return

            self._failures.append(now)
            self._prune(now)
            logger.info(
                "breaker_failure",
                failures=len(self._failures),
                threshold=self._threshold,
            )
            if len(self._failures) >= self._threshold:
                self._state = BreakerState.OPEN
                self._opened_at = now
                logger.warning(
                    "breaker_opened",
                    reason="failure_threshold",
                    failures=len(self._failures),
                    open_s=self._open_s,
                )

    def _prune(self, now: float) -> None:
        """丢掉窗口外的失败记录。

        参数：
            now: 当前时间。

        返回：
            无。
        """

        while self._failures and now - self._failures[0] > self._window_s:
            self._failures.popleft()

    def snapshot(self) -> dict[str, float | int | str]:
        """返回可观测快照，便于日志与调试。

        返回：
            含 state / failures / opened_at 的字典。
        """

        return {
            "state": self._state.value,
            "failures": len(self._failures),
            "opened_at": self._opened_at,
        }
