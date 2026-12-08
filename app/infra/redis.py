# 文件：app/infra/redis.py
"""Redis 异步客户端。

职责：
    构造 redis.asyncio 客户端，并提供 PING 就绪检查。

边界：
    不封装业务键名与序列化格式（会话、限流在后续步骤各自实现）。

依赖：
    redis>=5、Settings。
"""

from __future__ import annotations

from redis.asyncio import Redis

from app.core.config import Settings


def create_redis(settings: Settings) -> Redis:
    """创建 Redis 异步客户端。

    参数：
        settings: 应用配置，提供 host / port / password / db。

    返回：
        Redis 客户端；构造时不建立连接，第一次执行命令才连。

    规则：
        - decode_responses=True：读出来直接是 str，避免业务层到处 decode；
        - socket_timeout 必须设置，否则 Redis 卡住会把请求也卡住。
    """

    password = settings.redis_password.get_secret_value()

    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        # 空字符串要转成 None，否则 redis-py 会拿空密码去认证并报错
        password=password or None,
        db=settings.redis_db,
        decode_responses=True,
        socket_timeout=2.0,
        socket_connect_timeout=2.0,
        # 连接空闲时定期做健康检查，及时发现被服务端断开的连接
        health_check_interval=30,
    )


async def check_redis(client: Redis) -> None:
    """就绪检查：发送一次 PING。

    参数：
        client: 应用共享的 Redis 客户端。

    返回：
        无。收到 PONG 即代表 Redis 可用。

    异常：
        RedisError: 连不上、密码错误、超时等都会抛出。
    """

    await client.ping()
