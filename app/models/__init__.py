# 文件：app/models/__init__.py
"""ORM 模型包。

职责：
    导出 Base；导入 UsageRecord 以触发模型注册。

边界：
    不在导入时建表，不连接数据库。

依赖：
    仅本包的 base 与 usage 模块。
"""

from app.models.base import Base
from app.models.usage import UsageRecord

__all__ = ["Base", "UsageRecord"]
