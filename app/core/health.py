"""就绪检查注册表。

职责：
    登记"某个依赖当前是否可用"的检查函数，并在 /readyz 时并发执行。

边界：
    不建立真实连接（MySQL / Redis / Qdrant 的连接在 0.3 接入后注册进来）；
    不做结果缓存，每次 /readyz 都实打实地查。

依赖：
    仅标准库 asyncio 与日志模块。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from app.core.logging import get_logger

logger = get_logger(__name__)

# 检查函数类型：无参数、返回协程；成功即"就绪"，失败靠抛异常表达
CheckFunc = Callable[[], Awaitable[None]]

# 单项检查超时（秒）：依赖卡死时，/readyz 不能跟着一起卡死
DEFAULT_CHECK_TIMEOUT_S = 2.0


class ReadinessRegistry:
    """依赖就绪检查注册表。

    Attributes:
        _checks: 检查名 -> 检查函数；名字会原样出现在 /readyz 的返回里。
        _timeout_s: 单项检查的超时秒数。
    """

    def __init__(self, timeout_s: float = DEFAULT_CHECK_TIMEOUT_S) -> None:
        """初始化一个空注册表。

        参数：
            timeout_s: 单项检查超时秒数，必须大于 0；默认 2 秒。

        返回：
            无。

        异常：
            ValueError: timeout_s <= 0 时抛出，避免出现"永不超时"的检查。
        """

        if timeout_s <= 0:
            raise ValueError("timeout_s 必须大于 0")

        self._checks: dict[str, CheckFunc] = {}
        self._timeout_s = timeout_s

    def register(self, name: str, check: CheckFunc) -> None:
        """登记一项检查。

        参数：
            name: 检查名，要求在同一注册表内唯一；重复登记会覆盖旧函数。
            check: 无参协程函数；内部可以访问数据库、Redis 等依赖。

        返回：
            无。

        规则：
            检查函数不能抛 SystemExit / KeyboardInterrupt；普通异常都按"未就绪"处理。
        """

        self._checks[name] = check

    async def run(self) -> dict[str, str]:
        """并发执行全部检查。

        返回：
            {检查名: "ok"} 或 {检查名: "error: <异常类名>"}；
            空注册表返回空字典。

        规则：
            - 所有检查并发执行，总耗时约等于最慢的一项，而不是累加；
            - 单项超时记为 "error: timeout"；
            - 一项失败不影响其他项执行，便于一次看清所有故障；
            - 返回值里不带异常消息，避免把内部细节带到响应中。
        """

        if not self._checks:
            return {}

        async def run_one(name: str, check: CheckFunc) -> tuple[str, str]:
            """执行单项检查并吞掉异常，返回 (名字, 结果)。

            参数：
                name: 检查名。
                check: 检查函数。

            返回：
                ("mysql", "ok") 或 ("mysql", "error: ConnectionError") 这样的二元组。
            """

            try:
                # wait_for 会在超时后取消内部任务，防止连接卡住拖垮就绪检查
                await asyncio.wait_for(check(), timeout=self._timeout_s)
            except TimeoutError:
                # 超时是可预期故障，记 warning 即可，不需要堆栈
                logger.warning("readiness_check_timeout", check=name, timeout_s=self._timeout_s)
                return name, "error: timeout"
            except Exception as exc:
                # 这里必须吞掉异常：一项依赖失败不能影响其他项继续检查
                logger.warning("readiness_check_failed", check=name, exc_type=type(exc).__name__)
                return name, f"error: {type(exc).__name__}"

            return name, "ok"

        # gather 并发执行并等全部完成；return_exceptions 保持默认 False，
        # 因为 run_one 内部已经吞掉所有异常，不会把异常抛到 gather
        pairs = await asyncio.gather(
            *(run_one(name, check) for name, check in self._checks.items())
        )
        return dict(pairs)
