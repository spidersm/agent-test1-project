# 文件：app/infra/mysql.py
"""MySQL 异步引擎。

职责：
    构造 SQLAlchemy 异步引擎，并提供就绪检查用的最小查询。

边界：
    不定义表结构（ORM 模型在 4.1 引入）；不执行任何业务 SQL。

依赖：
    sqlalchemy[asyncio]、asyncmy、Settings。
"""

from __future__ import annotations

from sqlalchemy import text
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import Settings

# 空闲连接回收时间（秒）：要小于 MySQL 的 wait_timeout（默认 28800 秒），
# 取 1800 秒可以在连接被服务端断开之前主动换新，避免 "MySQL server has gone away"
_POOL_RECYCLE_S = 1800


def build_mysql_url(settings: Settings) -> URL:
    """构造 SQLAlchemy 连接串对象。

    参数：
        settings: 应用配置，提供 host / port / user / password / database。

    返回：
        URL 对象；密码单独存放，渲染字符串时可以隐藏。

    规则：
        用 URL.create 而不是手写字符串拼接——密码里出现 @ : / 等字符时，
        字符串拼接会拼出错误甚至泄露到日志里的连接串。
    """

    return URL.create(
        drivername="mysql+asyncmy",
        username=settings.mysql_user,
        password=settings.mysql_password.get_secret_value(),
        host=settings.mysql_host,
        port=settings.mysql_port,
        database=settings.mysql_database,
        # 显式指定字符集，避免中文在写入时被转成 latin1
        query={"charset": "utf8mb4"},
    )


def create_mysql_engine(settings: Settings) -> AsyncEngine:
    """创建异步引擎。

    参数：
        settings: 应用配置。

    返回：
        AsyncEngine；构造时不会建立任何连接，第一次执行 SQL 才连。

    副作用：
        无网络 IO；进程退出前必须调用 engine.dispose() 释放连接池。
    """

    return create_async_engine(
        build_mysql_url(settings),
        pool_size=settings.mysql_pool_size,
        # 固定池大小，不允许临时溢出：数据库连接被打满时宁可报错，也不拖垮整个数据库
        max_overflow=0,
        # 取连接前先 ping，自动剔除被服务端或中间网络断掉的死连接
        pool_pre_ping=True,
        pool_recycle=_POOL_RECYCLE_S,
        echo=False,
    )


async def check_mysql(engine: AsyncEngine) -> None:
    """就绪检查：确认能取到连接并执行最简单的查询。

    参数：
        engine: 应用共享的异步引擎。

    返回：
        无。成功即代表 MySQL 可用。

    异常：
        SQLAlchemyError: 连不上、认证失败、超时等都会抛出，由 ReadinessRegistry 捕获并记为未就绪。
    """

    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
