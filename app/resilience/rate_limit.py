# 文件：app/resilience/rate_limit.py
"""Redis 滑动窗口限流。

职责：
    按"用户 + 滑动窗口"限制单位时间内的新请求数；
    超限时返回建议等待秒数，供 API 写 Retry-After。

边界：
    不做鉴权、不做并发租约、不做全局限流；
    不做分布式时钟校准（使用 Redis 服务端 TIME，避免多应用实例时钟不一致）。

依赖：
    redis.asyncio。
"""

from __future__ import annotations

from dataclasses import dataclass

from redis.asyncio import Redis

# KEYS: [user_key]
# ARGV: [window_ms, limit, member]
# 返回 {是否放行(1/0), 建议等待毫秒数}
_CHECK_LUA = """
local key = KEYS[1]
local window_ms = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local member = ARGV[3]

local now = redis.call('TIME')
local now_ms = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)

redis.call('ZREMRANGEBYSCORE', key, '-inf', now_ms - window_ms)
local count = redis.call('ZCARD', key)

if count >= limit then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest[2] then
        retry_ms = tonumber(oldest[2]) + window_ms - now_ms
    end
    if retry_ms < 1 then
        retry_ms = 1
    end
    return {0, retry_ms}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return {1, 0}
"""

_USER_KEY_PREFIX = "rate:user:"


@dataclass(frozen=True)
class RateLimitDecision:
    """一次限流判定。

    Attributes:
        allowed: 是否允许本次请求。
        retry_after_s: 拒绝时建议等待的整秒数；允许时为 0。
    """

    allowed: bool
    retry_after_s: int


class SlidingWindowRateLimiter:
    """基于 Redis ZSet 的滑动窗口限流器。

    Attributes:
        _redis: 共享异步客户端（decode_responses=True）。
        _limit: 窗口内最多请求数。
        _window_s: 窗口长度（秒）。
    """

    def __init__(
        self,
        redis: Redis,
        *,
        limit: int = 20,
        window_s: float = 60.0,
    ) -> None:
        """创建限流器。

        参数：
            redis: 应用共享的 Redis 客户端。
            limit: 每个用户在一个窗口内最多允许的请求数，必须大于 0。
            window_s: 窗口长度（秒），必须大于 0。

        返回：
            无（构造函数）。

        异常：
            ValueError: limit 或 window_s 不在合法范围时抛出。

        副作用：
            无；构造时不会连接 Redis。
        """

        if limit < 1:
            raise ValueError("limit 必须大于等于 1")
        if window_s <= 0:
            raise ValueError("window_s 必须大于 0")

        self._redis = redis
        self._limit = limit
        self._window_s = window_s

    @staticmethod
    def _user_key(user_id: str) -> str:
        """用户限流键名。"""

        return f"{_USER_KEY_PREFIX}{user_id}"

    async def check(self, user_id: str, request_id: str) -> RateLimitDecision:
        """检查并消耗一次配额。

        参数：
            user_id: 已认证用户标识。
            request_id: 本次请求 ID，作为 ZSet 的唯一 member；同一请求不应重复计数。

        返回：
            RateLimitDecision；允许时已把本次请求写入窗口，拒绝时没有写入。

        副作用：
            修改 Redis 中的 rate:user:<user_id>；窗口长度由 PEXPIRE 控制。

        规则：
            检查、清理、计数、写入在同一条 Lua 中完成，避免并发下超卖。
        """

        window_ms = max(1, int(self._window_s * 1000))
        result = await self._redis.eval(
            _CHECK_LUA,
            1,
            self._user_key(user_id),
            window_ms,
            self._limit,
            request_id,
        )
        allowed = int(result[0]) == 1
        if allowed:
            return RateLimitDecision(allowed=True, retry_after_s=0)

        retry_ms = max(1, int(result[1]))
        retry_after_s = max(1, (retry_ms + 999) // 1000)
        return RateLimitDecision(allowed=False, retry_after_s=retry_after_s)
