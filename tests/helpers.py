# 文件：tests/helpers.py
"""测试用认证辅助。

职责：
    为接口测试直接签发一个合法 JWT，避免每个用例都走一次 PBKDF2 登录。

边界：
    不参与生产代码；不绕过 auth 依赖——生成的 token 仍由真实的
    get_current_user 验签。它只是省掉测试里重复的 /auth/token 调用。

依赖：
    app.core.security.create_access_token。
"""

from __future__ import annotations

from typing import Any

from app.core.security import create_access_token


def bearer_headers(app: Any, *, subject: str = "demo") -> dict[str, str]:
    """生成测试请求用的 Authorization 头。

    参数：
        app: 已创建的 FastAPI 应用，必须带 app.state.settings。
        subject: 要签发给哪个用户，默认是演示账号 demo。

    返回：
        {"Authorization": "Bearer <jwt>"}。

    副作用：
        无；不访问数据库、不写日志。
    """

    token = create_access_token(app.state.settings, subject=subject)
    return {"Authorization": f"Bearer {token.token}"}
