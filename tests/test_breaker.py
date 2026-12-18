# 文件：tests/test_breaker.py
"""熔断器测试。

覆盖：
1. 样本不足时，即使失败率 100% 也不打开；
2. 失败率严格大于阈值才打开（恰好 50% 不打开）；
3. OPEN 期间直接拒绝，冷却后进入 HALF_OPEN；
4. 半开最多放行 3 个探测，3 个成功闭合；
5. 半开失败立刻重新打开；
6. 窗口外样本不参与失败率；
7. 打开期间报上来的晚到失败不延长冷却
8. permit 中性释放（预检拒绝/取消）归还名额，不记成功也不记失败；
9. 旧代次 permit 的迟到结果被忽略；
10. 同一 permit 重复结算只生效一次。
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


async def test_below_min_requests_does_not_open() -> None:
    """两张失败票不够 3 个样本，第三张才打开。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=3,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )

    for _ in range(2):
        permit = await breaker.allow()
        assert permit.allowed is True
        await permit.fail()

    assert breaker.state is BreakerState.CLOSED

    permit = await breaker.allow()
    await permit.fail()
    assert breaker.state is BreakerState.OPEN


async def test_failure_rate_must_exceed_threshold() -> None:
    """1 失败 1 成功恰好 50%，不打开；再来 1 个失败才打开。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=2,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )

    await (await breaker.allow()).fail()
    await (await breaker.allow()).succeed()
    assert breaker.state is BreakerState.CLOSED

    await (await breaker.allow()).fail()
    assert breaker.state is BreakerState.OPEN


async def test_open_rejects_until_cooldown() -> None:
    """冷却期内 allow 返回拒绝；冷却结束后第一个请求转为半开探测。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )
    first = await breaker.allow()
    await first.fail()
    assert breaker.state is BreakerState.OPEN

    denied = await breaker.allow()
    assert denied.allowed is False

    clock.advance(29)
    denied = await breaker.allow()
    assert denied.allowed is False

    clock.advance(2)
    probe = await breaker.allow()
    assert probe.allowed is True
    assert probe.probe is True
    assert breaker.state is BreakerState.HALF_OPEN


async def test_half_open_allows_three_probes_and_closes() -> None:
    """半开名额最多 3 个；3 个都成功才闭合。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        half_open_probes=3,
        clock=clock,
    )
    await (await breaker.allow()).fail()
    clock.advance(31)

    probes = [await breaker.allow() for _ in range(3)]
    assert all(probe.allowed and probe.probe for probe in probes)
    denied = await breaker.allow()
    assert denied.allowed is False

    await probes[0].succeed()
    await probes[1].succeed()
    assert breaker.state is BreakerState.HALF_OPEN

    await probes[2].succeed()
    assert breaker.state is BreakerState.CLOSED


async def test_neutral_release_frees_slot_and_allows_replacement() -> None:
    """一个探测被中性释放后，名额归还；补位探测成功仍能闭合。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        half_open_probes=3,
        clock=clock,
    )
    await (await breaker.allow()).fail()
    clock.advance(31)

    p1 = await breaker.allow()
    p2 = await breaker.allow()
    p3 = await breaker.allow()
    await p1.release()

    snapshot = breaker.snapshot()
    assert snapshot["half_open_used"] == 2
    assert snapshot["half_open_successes"] == 0

    replacement = await breaker.allow()
    assert replacement.allowed is True
    assert replacement.probe is True

    await p2.succeed()
    await p3.succeed()
    assert breaker.state is BreakerState.HALF_OPEN

    await replacement.succeed()
    assert breaker.state is BreakerState.CLOSED


async def test_neutral_release_does_not_add_window_samples() -> None:
    """预检拒绝/取消用的 release 不应计入成功或失败样本。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )
    permit = await breaker.allow()
    await permit.release()

    snapshot = breaker.snapshot()
    assert snapshot["failures"] == 0
    assert snapshot["successes"] == 0
    assert snapshot["total"] == 0
    assert breaker.state is BreakerState.CLOSED


async def test_half_open_failure_reopens() -> None:
    """半开状态失败一次立刻重新打开，不等待其他探测。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )
    await (await breaker.allow()).fail()
    clock.advance(31)
    probe = await breaker.allow()

    await probe.fail()
    assert breaker.state is BreakerState.OPEN


async def test_outcomes_outside_window_are_ignored() -> None:
    """窗口外的失败不计入阈值。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=2,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )

    await (await breaker.allow()).fail()
    clock.advance(11)
    await (await breaker.allow()).fail()

    assert breaker.state is BreakerState.CLOSED


async def test_stale_permit_outcome_does_not_extend_cooldown() -> None:
    """旧代次 permit 的迟到失败不污染新状态，也不延长冷却。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )
    first = await breaker.allow()
    second = await breaker.allow()

    await first.fail()
    assert breaker.state is BreakerState.OPEN

    clock.advance(20)
    await second.fail()

    clock.advance(11)
    probe = await breaker.allow()
    assert probe.allowed is True
    assert breaker.state is BreakerState.HALF_OPEN


async def test_double_settle_is_ignored() -> None:
    """同一个 permit 先成功再失败，失败调用不应二次生效。"""

    clock = FakeClock()
    breaker = CircuitBreaker(
        window_s=10,
        min_requests=1,
        failure_rate=0.5,
        open_s=30,
        clock=clock,
    )
    await (await breaker.allow()).fail()
    clock.advance(31)
    probe = await breaker.allow()

    await probe.succeed()
    await probe.fail()

    snapshot = breaker.snapshot()
    assert breaker.state is BreakerState.HALF_OPEN
    assert snapshot["half_open_successes"] == 1
