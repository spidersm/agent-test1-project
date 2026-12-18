# 文件：app/models/base.py
"""ORM 基类与 UTC 时间工具。

职责：
    提供 DeclarativeBase 与统一的 UTC 时间函数，供所有模型继承/使用。

边界：
    不定义业务表，不连接数据库。

依赖：
    SQLAlchemy 2.0 ORM、标准库 datetime。
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy.orm import DeclarativeBase


def utc_now() -> datetime:
    """返回当前 UTC 时间，去掉时区信息。

    返回：
        UTC 的 naive datetime，用于 MySQL DATETIME。

    为什么去掉 tzinfo：
        MySQL 的 DATETIME 不保存时区；若应用里混用 aware 与 naive，
        不同驱动读出来的对象类型不一致。统一存 UTC naive，并在查询边界同样使用 UTC naive。
    """

    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    """所有 ORM 模型的基类。

    继承它的类会自动注册到 Base.metadata；建表时只需调用
    Base.metadata.create_all，不需要再手工收集表对象。
    """
