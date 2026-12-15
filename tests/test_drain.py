# 文件：tests/test_drain.py
"""优雅停机测试。

覆盖三件事：
1. enter/leave 正确计数；
2. 停机后 enter 返回 False；
3. drain 等待在途请求结束，超时返回 False。
"""

from __future__ import annotations

import asyncio

from app.resilience.drain import DrainController


async def test_enter_and_leave() -> None:
    """计数随进入与离开变化。"""

    drain = DrainController(timeout_s=1)

    assert await drain.enter() is True
    assert drain.active == 1

    await drain.leave()
    assert drain.active == 0


async def test_enter_rejected_when_draining() -> None:
    """停机开始后不再接收新请求。"""

    drain = DrainController(timeout_s=1)
    result = await drain.drain()

    assert result is True
    assert await drain.enter() is False


async def test_drain_waits_for_active() -> None:
    """drain 要等在途请求结束才返回。"""

    drain = DrainController(timeout_s=2)
    await drain.enter()

    task = asyncio.create_task(drain.drain())
    await asyncio.sleep(0.05)
    assert task.done() is False

    await drain.leave()
    assert await task is True


async def test_drain_timeout() -> None:
    """超时仍有在途请求时返回 False，不无限等待。"""

    drain = DrainController(timeout_s=0.1)
    await drain.enter()

    assert await drain.drain() is False
