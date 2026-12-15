# 文件：tests/test_lease.py
"""并发租约测试。

覆盖四件事：
1. 单用户额度限制；
2. 全局额度限制；
3. 释放后额度归还；
4. TTL 存在（进程崩溃可自愈）。
"""

from __future__ import annotations

import fakeredis.aioredis

from app.resilience.lease import StreamLeaseManager


def _redis() -> fakeredis.aioredis.FakeRedis:
    """进程内 Redis。"""

    return fakeredis.aioredis.FakeRedis(decode_responses=True)


async def test_per_user_limit() -> None:
    """同一个用户最多 2 条流。"""

    manager = StreamLeaseManager(_redis(), per_user=2, global_limit=10, ttl_s=30)

    assert await manager.acquire("u1") is True
    assert await manager.acquire("u1") is True
    assert await manager.acquire("u1") is False


async def test_global_limit() -> None:
    """不同用户共享全局额度。"""

    manager = StreamLeaseManager(_redis(), per_user=5, global_limit=2, ttl_s=30)

    assert await manager.acquire("u1") is True
    assert await manager.acquire("u2") is True
    assert await manager.acquire("u3") is False


async def test_release_returns_capacity() -> None:
    """释放后额度立刻归还。"""

    manager = StreamLeaseManager(_redis(), per_user=1, global_limit=10, ttl_s=30)

    assert await manager.acquire("u1") is True
    assert await manager.acquire("u1") is False

    await manager.release("u1")

    assert await manager.acquire("u1") is True


async def test_ttl_is_set_for_self_healing() -> None:
    """租约键必须有 TTL，进程崩溃后才会自动回收。"""

    redis = _redis()
    manager = StreamLeaseManager(redis, per_user=1, global_limit=10, ttl_s=30)

    await manager.acquire("u1")

    ttl = await redis.ttl("lease:user:u1")

    assert 0 < ttl <= 30
