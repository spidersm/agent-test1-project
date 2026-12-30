# 文件：app/resilience/breaker.py
"""三态熔断器。

职责：
    在滑动窗口内统计上游成功/失败，样本足够且失败率超过阈值时打开；
    冷却后用 permit 管理半开探测名额；
    进入半开，最多放行指定数量的探测请求，成功则闭合、失败则重新打开；
    每个 permit 必须且只能结算一次：成功、失败或中性释放

边界：
    状态在进程内存里，多实例之间不共享（5.4 再接 Redis/网格）；
    不做重试（重试在 client 内部，熔断解决的是"持续故障"）；
    本模块只认调用方提交的上游结果；预检失败、取消、本地异常一律走中性释放；
    不把客户端主动断开算作上游故障。

依赖：
    标准库 asyncio / time / collections；app.core.logging（状态变化日志）。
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


class _Outcome(StrEnum):
    """permit 的三种结算结果。

    SUCCESS/FAILURE 是上游结果；NEUTRAL 表示这个请求没有产生上游结果。
    """

    SUCCESS = "success"
    FAILURE = "failure"
    NEUTRAL = "neutral"


class CircuitBreaker:
    """三态熔断器。

    Attributes:
        _failures: 窗口内失败的完成时间戳。
        _successes: 窗口内成功的时间戳。
        _state: 当前状态。
        _opened_at: 最近一次打开的时间。
        _half_open_used: 半开轮次中已占用、尚未中性释放的探测名额数。
        _half_open_successes: 半开轮次中已成功的探测数。
        _generation: 状态代次；每次状态转移自增，用于忽略旧 permit 的迟到结算。
        _lock: 保护状态、窗口与 permit 结算的异步锁。
    """

    def __init__(
        self,
        *,
        window_s: float = 20.0,
        min_requests: int = 20,
        failure_rate: float = 0.5,
        open_s: float = 30.0,
        half_open_probes: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """创建熔断器。

        参数：
            window_s: 统计窗口长度（秒），必须大于 0。
            min_requests: 判定失败率的最少样本数，必须大于等于 1。
            failure_rate: 失败率阈值，取值 (0, 1]；失败率严格大于它才打开。
            open_s: 打开后多久进入半开（秒），必须大于 0。
            half_open_probes: 半开轮次可占用的探测名额数，必须大于等于 1。
            clock: 时间源；测试可注入假时钟。

        返回：
            无（构造函数）。

        异常：
            ValueError: 任一参数不在合法范围时抛出，避免线上跑出无效状态机。

        副作用：
            无；状态只保存在调用方传入的实例里。
        """

        if window_s <= 0:
            raise ValueError("window_s 必须大于 0")
        if min_requests < 1:
            raise ValueError("min_requests 必须大于等于 1")
        if not 0.0 < failure_rate <= 1.0:
            raise ValueError("failure_rate 必须落在 (0, 1] 内")
        if open_s <= 0:
            raise ValueError("open_s 必须大于 0")
        if half_open_probes < 1:
            raise ValueError("half_open_probes 必须大于等于 1")

        self._window_s = window_s
        self._min_requests = min_requests
        self._failure_rate = failure_rate
        self._open_s = open_s
        self._probes = half_open_probes
        self._clock = clock

        self._failures: deque[float] = deque()
        self._successes: deque[float] = deque()
        self._state = BreakerState.CLOSED
        self._opened_at = 0.0
        self._half_open_used = 0
        self._half_open_successes = 0
        self._generation = 0
        self._lock = asyncio.Lock()

    @property
    def state(self) -> BreakerState:
        """当前状态（只读快照）。"""

        return self._state

    async def allow(self) -> BreakerPermit:
        """判断本次请求是否放行，并在半开时占用一个探测名额。

        返回：
            BreakerPermit。`allowed=False` 表示拒绝；`probe=True` 表示本次
            占用了一个 HALF_OPEN 名额，调用方必须在结束时 succeed/fail/release。

        规则：
            - CLOSED：放行，不占半开名额；
            - OPEN：冷却期内拒绝；冷却结束转 HALF_OPEN，并放行第 1 个探测；
            - HALF_OPEN：还有空名额就放行；名额耗尽则拒绝。
        """

        async with self._lock:
            now = self._clock()

            if self._state is BreakerState.CLOSED:
                return self._issue(allowed=True, probe=False)

            if self._state is BreakerState.OPEN:
                elapsed = now - self._opened_at
                if elapsed < self._open_s:
                    logger.debug(
                        "breaker_rejected",
                        retry_after_s=round(self._open_s - elapsed, 3),
                    )
                    return self._issue(allowed=False, probe=False)

                # 冷却结束：进入半开，探测计数从 0 开始
                self._state = BreakerState.HALF_OPEN
                self._generation += 1
                self._half_open_used = 0
                self._half_open_successes = 0
                logger.info("breaker_half_open", open_s=self._open_s)

            # 半开阶段只放行有限个探测，避免恢复瞬间被全部流量打满
            if self._half_open_used >= self._probes:
                logger.debug(
                    "breaker_probe_limit_reached",
                    probes=self._probes,
                    successes=self._half_open_successes,
                )
                return self._issue(allowed=False, probe=False)

            self._half_open_used += 1
            return self._issue(allowed=True, probe=True)

    def _issue(self, *, allowed: bool, probe: bool) -> BreakerPermit:
        """在持锁状态下构造一个 permit。

        参数：
            allowed: 是否放行。
            probe: 是否占用了 HALF_OPEN 的探测名额。

        返回：
            BreakerPermit。
        """

        return BreakerPermit(
            self,
            allowed=allowed,
            probe=probe,
            generation=self._generation,
        )

    async def _settle(self, permit: BreakerPermit, outcome: _Outcome) -> None:
        """结算一个 permit（幂等；只有第一次调用生效）。

        参数：
            permit: 准入时发出的凭据。
            outcome: 成功、失败或中性。

        返回：
            无。

        副作用：
            可能改变窗口、半开计数或熔断状态。
        """

        async with self._lock:
            if permit._settled:
                return
            permit._settled = True

            if not permit.allowed:
                return
            if permit._generation != self._generation:
                # 结算发生在状态转移之后：旧请求的成败不能污染新一轮状态
                return

            now = self._clock()

            if self._state is BreakerState.HALF_OPEN:
                if not permit.probe:
                    return
                if outcome is _Outcome.SUCCESS:
                    self._half_open_successes += 1
                    if self._half_open_successes >= self._probes:
                        self._close()
                    return
                if outcome is _Outcome.FAILURE:
                    self._open(now, reason="half_open_failure")
                    return

                # 中性释放：把名额还回去，允许新的请求补一个真正的探测
                self._half_open_used = max(0, self._half_open_used - 1)
                logger.debug(
                    "breaker_probe_released",
                    used=self._half_open_used,
                    probes=self._probes,
                )
                return

            if self._state is BreakerState.CLOSED:
                if permit.probe:
                    return
                if outcome is _Outcome.NEUTRAL:
                    return

                if outcome is _Outcome.SUCCESS:
                    self._successes.append(now)
                else:
                    self._failures.append(now)
                self._prune(now)
                if outcome is _Outcome.FAILURE:
                    logger.info(
                        "breaker_failure",
                        failures=len(self._failures),
                        successes=len(self._successes),
                        total=len(self._failures) + len(self._successes),
                        failure_rate=round(self._current_failure_rate(), 4),
                        threshold=self._failure_rate,
                    )
                self._maybe_open(now)

    def _current_failure_rate(self) -> float:
        """当前窗口内的失败率。

        返回：
            失败数 / 总样本数；窗口为空时返回 0.0。
        """

        total = len(self._failures) + len(self._successes)
        if total == 0:
            return 0.0
        return len(self._failures) / total

    def _prune(self, now: float) -> None:
        """丢掉窗口外的时间戳。

        参数：
            now: 当前时间。

        返回：
            无。
        """

        cutoff = now - self._window_s
        while self._failures and self._failures[0] <= cutoff:
            self._failures.popleft()
        while self._successes and self._successes[0] <= cutoff:
            self._successes.popleft()

    def _maybe_open(self, now: float) -> None:
        """样本数与失败率同时满足时打开熔断。

        参数：
            now: 当前时间。

        返回：
            无。

        副作用：
            可能把状态切换为 OPEN 并写 warning 日志。
        """

        total = len(self._failures) + len(self._successes)
        # print("MAYBE_OPEN total=", total, "window_failures=", len(self._failures))
        if total < self._min_requests:
            return

        rate = len(self._failures) / total
        if rate > self._failure_rate:
            self._open(now, reason="failure_rate")

    def _open(self, now: float, *, reason: str) -> None:
        """切到 OPEN 并开启新代次。

        参数：
            now: 当前时间。
            reason: "failure_rate" 或 "half_open_failure"。

        返回：
            无。
        """

        self._state = BreakerState.OPEN
        self._opened_at = now
        self._generation += 1
        self._half_open_used = 0
        self._half_open_successes = 0
        logger.warning(
            "breaker_opened",
            reason=reason,
            failures=len(self._failures),
            successes=len(self._successes),
            total=len(self._failures) + len(self._successes),
            failure_rate=round(self._current_failure_rate(), 4),
            threshold=self._failure_rate,
            open_s=self._open_s,
        )

    def _close(self) -> None:
        """切到 CLOSED 并清空窗口。"""

        self._state = BreakerState.CLOSED
        self._generation += 1
        self._successes.clear()
        self._failures.clear()
        self._half_open_used = 0
        self._half_open_successes = 0
        logger.info("breaker_closed", probes=self._probes)

    def snapshot(self) -> dict[str, float | int | str]:
        """返回可观测快照，便于日志与调试。

        返回：
            含状态、窗口计数、半开名额和代次的字典。

        副作用：
            会按当前时钟清理窗口外的记录。
        """

        now = self._clock()
        self._prune(now)
        return {
            "state": self._state.value,
            "failures": len(self._failures),
            "successes": len(self._successes),
            "total": len(self._failures) + len(self._successes),
            "failure_rate": round(self._current_failure_rate(), 4),
            "opened_at": self._opened_at,
            "half_open_used": self._half_open_used,
            "half_open_successes": self._half_open_successes,
            "generation": self._generation,
        }


class BreakerPermit:
    """一次熔断器准入的结果与结算凭据。

    每个 permit 必须且只能结算一次：
        succeed() -> 上游成功；
        fail() -> 上游失败；
        release() -> 没有上游结果（预检拒绝、取消、提前退出等）。

    三种方法都是幂等的：重复调用或迟到调用不会再次改变状态。
    """

    def __init__(
        self,
        breaker: CircuitBreaker,
        *,
        allowed: bool,
        probe: bool,
        generation: int,
    ) -> None:
        """保存结算所需信息；由 CircuitBreaker.allow() 调用。"""

        self._breaker = breaker
        self.allowed = allowed
        self.probe = probe
        self._generation = generation
        self._settled = False

    async def succeed(self) -> None:
        """提交上游成功；仅在上游正常完成时调用。"""

        await self._breaker._settle(self, _Outcome.SUCCESS)

    async def fail(self) -> None:
        """提交上游失败；仅在确定是上游故障时调用。"""

        await self._breaker._settle(self, _Outcome.FAILURE)

    async def release(self) -> None:
        """中性释放探测名额；不改变成功/失败样本。"""

        await self._breaker._settle(self, _Outcome.NEUTRAL)
