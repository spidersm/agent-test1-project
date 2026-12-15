# 文件：app/resilience/lease.py
"""SSE 并发租约。

职责：
    用 Redis 计数器限制"同一用户/全局同时活跃的流式连接数"。

边界：
    不做按分钟限流（项目 A）；不做排队，超限直接拒绝。

依赖：
    redis.asyncio。
"""

from __future__ import annotations

from redis.asyncio import Redis

# KEYS: [user_key, global_key]
# ARGV: [per_user, global_limit, ttl_s]
# 返回 1 表示获取成功，0 表示超限
_ACQUIRE_LUA = """
local user_key = KEYS[1]
local global_key = KEYS[2]
local per_user = tonumber(ARGV[1])
local global_limit = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])

local user_count = tonumber(redis.call('GET', user_key) or '0')
local global_count = tonumber(redis.call('GET', global_key) or '0')

if user_count >= per_user or global_count >= global_limit then
  return 0
end

redis.call('INCR', user_key)
redis.call('EXPIRE', user_key, ttl)
redis.call('INCR', global_key)
redis.call('EXPIRE', global_key, ttl)
return 1
"""

# 释放：两个计数各减一，减到 0 直接删键
_RELEASE_LUA = """
local keys = {KEYS[1], KEYS[2]}
for i = 1, #keys do
  local value = tonumber(redis.call('GET', keys[i]) or '0')
  if value > 1 then
    redis.call('DECR', keys[i])
  else
    redis.call('DEL', keys[i])
  end
end
return 1
"""

_USER_KEY = "lease:user:{user_id}"
_GLOBAL_KEY = "lease:global"


class StreamLeaseManager:
    """SSE 并发租约管理器。

    Attributes:
        _redis: 共享客户端。
        _per_user: 单用户并发上限。
        _global_limit: 全局并发上限。
        _ttl_s: 租约有效期；进程崩溃后靠它自动回收。
    """

    def __init__(
        self,
        redis: Redis,
        *,
        per_user: int = 3,
        global_limit: int = 200,
        ttl_s: int = 90,
    ) -> None:
        """创建管理器。

        参数：
            redis: 异步客户端（decode_responses=True）。
            per_user: 单用户同时活跃的流上限。
            global_limit: 全局同时活跃的流上限。
            ttl_s: 租约 TTL（秒）。
        """

        self._redis = redis
        self._per_user = per_user
        self._global_limit = global_limit
        self._ttl_s = ttl_s

    @property
    def renew_interval_s(self) -> float:
        """建议的续租间隔：TTL 的三分之一。"""

        return self._ttl_s / 3

    @staticmethod
    def _user_key(user_id: str) -> str:
        """用户维度计数键。"""

        return _USER_KEY.format(user_id=user_id)

    async def acquire(self, user_id: str) -> bool:
        """尝试获取一条租约。

        参数：
            user_id: 用户标识；未登录时可用 "anonymous"。

        返回：
            True 表示获取成功；False 表示超过单用户或全局上限。

        规则：
            "检查 + 自增" 在同一个 Lua 脚本里完成，避免并发超卖。
        """
        # 执行 Lua 脚本，Redis 内原子运行，2 个 KEYS
        result = await self._redis.eval(
            _ACQUIRE_LUA,
            2,
            self._user_key(user_id),
            _GLOBAL_KEY,
            self._per_user,
            self._global_limit,
            self._ttl_s,
        )
        return int(result) == 1

    async def release(self, user_id: str) -> None:
        """释放一条租约。

        参数：
            user_id: 用户标识。

        返回：
            无。

        规则：
            计数减到 0 时直接删键；重复释放不会把计数减成负数。
        """

        await self._redis.eval(
            _RELEASE_LUA,
            2,
            self._user_key(user_id),
            _GLOBAL_KEY,
        )

    async def renew(self, user_id: str) -> None:
        """续租。

        参数：
            user_id: 用户标识。

        返回：
            无。

        规则：
            只对已存在的键续期，不会凭空创建计数。
        """

        pipe = self._redis.pipeline()  # 建管道，两条命令一次往返
        pipe.expire(self._user_key(user_id), self._ttl_s)  # 用户键续期
        pipe.expire(_GLOBAL_KEY, self._ttl_s)  # 全局键续期
        await pipe.execute()
