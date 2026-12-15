# 文件：tests/test_breaker.py
"""熔断器测试。

覆盖四种状态转换：
1. 窗口内失败达到阈值 → OPEN；
2. OPEN 期间直接拒绝；
3. 冷却结束 → HALF_OPEN 放行；
4. 半开连续成功 → CLOSED；半开失败 → 立刻 OPEN。
"""

from __future__ import annotations

from app.resilience.breaker import BreakerState, CircuitBreaker


class FakeClock:
    """可手动推进的时钟。"""

    def __init__(self) -> None:
        """从 0 开始。"""

        self.now = 0.0

    def __call__(self) -> float:
        """返回当前时间。"""

        return self.now

    def advance(self, seconds: float) -> None:
        """推进时间。"""

        self.now += seconds


async def test_opens_after_threshold() -> None:
    """窗口内失败数达到阈值即打开。"""

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, window_s=10, open_s=30, clock=clock)

    for _ in range(3):
        await breaker.record_failure()

    assert breaker.state is BreakerState.OPEN
    assert await breaker.allow() is False


async def test_open_rejects_until_cooldown() -> None:
    """冷却期内一律拒绝，冷却结束后半开放行。"""

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, window_s=10, open_s=30, clock=clock)
    await breaker.record_failure()

    clock.advance(29)
    assert await breaker.allow() is False

    clock.advance(2)
    assert await breaker.allow() is True
    assert breaker.state is BreakerState.HALF_OPEN


async def test_half_open_success_closes() -> None:
    """半开状态下连续成功达到探测数即闭合。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=1,
        window_s=10,
        open_s=30,
        half_open_probes=2,
        clock=clock,
    )
    await breaker.record_failure()
    clock.advance(31)
    assert await breaker.allow() is True

    await breaker.record_success()
    assert breaker.state is BreakerState.HALF_OPEN

    await breaker.record_success()
    assert breaker.state is BreakerState.CLOSED


async def test_half_open_failure_reopens() -> None:
    """半开状态下只要失败一次，立刻重新打开。"""

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, window_s=10, open_s=30, clock=clock)
    await breaker.record_failure()
    clock.advance(31)
    assert await breaker.allow() is True

    await breaker.record_failure()

    assert breaker.state is BreakerState.OPEN


async def test_failures_outside_window_are_ignored() -> None:
    """窗口外的失败不计入阈值。"""

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, window_s=10, open_s=30, clock=clock)

    await breaker.record_failure()
    clock.advance(11)
    await breaker.record_failure()

    assert breaker.state is BreakerState.CLOSED


async def test_open_failures_do_not_extend_cooldown() -> None:
    """熔断打开期间报上来的在途失败，不能把冷却起点往后推。"""

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, window_s=10, open_s=30, clock=clock)
    await breaker.record_failure()
    assert breaker.state is BreakerState.OPEN

    # 打开后第 20 秒，又有一条在途请求失败
    clock.advance(20)
    await breaker.record_failure()

    # 从第一次打开算起满 30 秒就该进入半开，而不是从第 20 秒重新算
    clock.advance(11)
    assert await breaker.allow() is True
    assert breaker.state is BreakerState.HALF_OPEN
