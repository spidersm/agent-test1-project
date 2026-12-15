# 文件：app/resilience/drain.py
"""优雅停机。

职责：
    记录在途请求数；停机时停止接收新请求，并等待在途请求结束。

边界：
    只做计数与等待，不负责关闭连接池（main 的生命周期负责）。

依赖：
    仅 asyncio。
"""

from __future__ import annotations

import asyncio


class DrainController:
    """在途计数与停机等待。

    Attributes:
        _active: 当前在途请求数。
        _draining: 是否正在停机。
        _timeout_s: 等待上限。
        _cond: 用于唤醒等待者的条件变量。
    """

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        """创建控制器。

        参数：
            timeout_s: 等待在途请求结束的最长时间（秒）。
        """

        self._active = 0
        self._draining = False
        self._timeout_s = timeout_s
        self._cond = asyncio.Condition()

    @property
    def active(self) -> int:
        """当前在途请求数。"""

        return self._active

    @property
    def draining(self) -> bool:
        """是否已进入停机流程。"""

        return self._draining

    async def enter(self) -> bool:
        """登记一个在途请求。

        返回：
            True 表示登记成功；False 表示正在停机，应拒绝新请求。
        """
        # 获取内部锁，退出时自动释放
        async with self._cond:
            if self._draining:
                return False
            self._active += 1
            return True

    async def leave(self) -> None:
        """注销一个在途请求，并唤醒等待者。

        返回：
            无。
        """

        async with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()

    async def drain(self) -> bool:
        """进入停机状态并等待在途请求结束。

        返回：
            True 表示在超时前清空；False 表示超时仍有在途请求。

        规则：
            调用后 enter() 一律返回 False，保证不再接新请求。
        """

        async with self._cond:
            self._draining = True
            try:
                await asyncio.wait_for(
                    self._cond.wait_for(lambda: self._active == 0),
                    timeout=self._timeout_s,
                )
                return True
            except TimeoutError:
                return False
