# 文件：app/memory/store.py
"""Redis 会话存储。

职责：
    1) 追加消息、读取历史、裁剪到固定条数、设置 TTL；
    2) 维护会话索引，支持按最近活跃排序的会话列表；
    3) 提供用户级 request_id 幂等占位。

边界：
    不做 token 预算裁剪（app.memory.context 负责）；
    不做身份校验——调用方必须先通过 JWT 并传入 user_id。

依赖：
    redis.asyncio、app.schemas.chat。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import cast

from redis.asyncio import Redis

from app.schemas.chat import ChatMessage

# 用户级键前缀
# 所有会话相关键都落在 chat:user:<user_id>: 下面，跨用户不可能读写同一份数据
_USER_KEY_PREFIX = "chat:user:"


class SessionStore:
    """基于 Redis 的用户级会话存储。

    Attributes:
        _redis: 共享的异步客户端（decode_responses=True）。
        _user_id: JWT subject；键空间隔离的归属。
        _ttl_s: 会话键的过期时间。
        _max_messages: 单个会话保留的最大消息条数。
    """

    def __init__(
        self, redis: Redis, *, user_id: str, ttl_s: int = 86400, max_messages: int = 40
    ) -> None:
        """创建存储。

        参数：
            redis: 已初始化的异步客户端。
            user_id: JWT subject；不能为空，所有键都使用它作为命名空间。
            ttl_s: 消息与元信息的过期时间（秒）。
            max_messages: 单会话最大消息条数，超过后用 LTRIM 丢掉最旧的。

        返回：
            无（构造函数）。

        异常：
            ValueError: user_id 为空时抛出，防止写入 chat:user::session 这种共享命名空间。

        副作用：
            无；构造时不会访问 Redis。
        """

        if not user_id:
            raise ValueError("user_id 不能为空")
        self._redis = redis
        self._user_id = user_id
        self._ttl_s = ttl_s
        self._max_messages = max_messages

    def _scope(self) -> str:
        """当前用户的键前缀。"""

        return f"{_USER_KEY_PREFIX}{self._user_id}"

    def _messages_key(self, session_id: str) -> str:
        """消息 List 的键名。"""

        return f"{self._scope()}:session:{session_id}:messages"

    def _meta_key(self, session_id: str) -> str:
        """会话元信息的键名。"""

        return f"{self._scope()}:session:{session_id}:meta"

    def _index_key(self) -> str:
        """用户级会话索引键。"""

        return f"{self._scope()}:sessions"

    async def append_messages(self, session_id: str, messages: Sequence[ChatMessage]) -> None:
        """追加一条或多条消息。

        参数：
            session_id: 会话标识。
            messages: 要追加的消息（通常一条）。

        返回：
            无。

        副作用：
            - 写入 List 并 LTRIM 到最近 N 条；
            - 刷新消息与元信息 TTL；
            - 更新会话索引的活跃时间。

        规则：
            用 pipeline 一次提交，避免"写了消息但没设 TTL"的中间态。
        """

        if not messages:
            return

        # 将pydantic模型转换为字典
        payloads = [message.model_dump_json() for message in messages]
        now = time.time()

        # 性能优化技术，它允许通过单个网络请求同时发送多个命令到 Redis 服务器
        # 减少网络延迟对性能的影响
        # 非原子性
        pipe = self._redis.pipeline()
        pipe.rpush(self._messages_key(session_id), *payloads)
        pipe.ltrim(self._messages_key(session_id), -self._max_messages, -1)
        pipe.expire(self._messages_key(session_id), self._ttl_s)
        pipe.hset(self._meta_key(session_id), mapping={"updated_at": str(now)})
        pipe.expire(self._meta_key(session_id), self._ttl_s)
        pipe.zadd(self._index_key(), {session_id: now})
        await pipe.execute()

    async def load_messages(self, session_id: str) -> list[ChatMessage]:
        """读取当前用户某个会话的全部历史消息（已按时间正序）。

        参数：
            session_id: 会话标识。

        返回：
            消息列表；当前用户没有这个会话时返回空列表。

        异常：
            pydantic.ValidationError: 存储里的 JSON 结构不合法（通常是版本升级导致），
                                      让错误暴露出来，而不是静默丢消息。

        规则：
            键由 user_id 决定，另一个用户即使猜到 session_id 也读不到这里的数据。
        """

        raw = await self._redis.lrange(self._messages_key(session_id), 0, -1)
        return [ChatMessage.model_validate_json(item) for item in raw]

    async def list_sessions(self, *, limit: int = 20, offset: int = 0) -> list[str]:
        """按最近活跃倒序列出当前用户的会话

        参数：
            limit: 返回条数，1–100。
            offset: 偏移量，用于分页。

        返回：
            会话 ID 列表；已过期（键不存在）的僵尸条目会被过滤掉。

        规则：
            只读当前用户的索引，不暴露其他用户的会话 ID。
        """

        ids_raw = await self._redis.zrevrange(self._index_key(), offset, offset + limit - 1)
        if not ids_raw:
            return []

        # 使用 cast 强行告诉 mypy，经过 decode_responses=True 配置后，这里就是 list[str]
        ids = cast(list[str], ids_raw)

        pipe = self._redis.pipeline()
        for session_id in ids:
            pipe.exists(self._messages_key(session_id))
        exists_flags = await pipe.execute()

        return [session_id for session_id, exists in zip(ids, exists_flags, strict=True) if exists]

    async def delete_session(self, session_id: str) -> None:
        """删除当前用户的一个会话（消息、元信息、索引）。

        参数：
            session_id: 会话标识。

        返回：
            无。

        副作用：
            删除当前用户的 messages、meta 与索引成员；不会影响其他用户。
        """

        pipe = self._redis.pipeline()
        pipe.delete(self._messages_key(session_id))
        pipe.delete(self._meta_key(session_id))
        pipe.zrem(self._index_key(), session_id)
        await pipe.execute()

    async def acquire_request(self, request_id: str, *, ttl_s: int = 120) -> bool:
        """为一次请求占位，用于防重复提交。

        参数：
            request_id: 请求 ID，来自中间件。
            ttl_s: 占位有效期（秒）。

        返回：
            第一次返回 True；重复请求返回 False。

        规则：
            幂等键也带 user_id：不同用户可以使用相同 request_id，互不影响；
            只防重复提交，不重放上次结果——结果重放需要缓存最终响应，属于后续优化。
        """

        acquired = await self._redis.set(
            f"{self._scope()}:idem:{request_id}",
            "1",
            nx=True,
            ex=ttl_s,
        )
        return bool(acquired)
