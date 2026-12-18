"""pytest 全局配置。

必须在导入 app 之前把环境切成 test：
test 环境不校验真实 Key，但 JWT/演示账号配置仍然需要；
这里注入固定的测试密钥与测试密码散列，保证 CI 无外网、无真实密钥也能跑。
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

# 注意：这一行必须在任何 app 模块被导入之前执行
os.environ["APP_ENV"] = "test"
# [新增 L20-L29] 注入测试鉴权配置 --modifies
# 测试专用 JWT 密钥（不是生产值）；长度满足配置校验的下限
os.environ.setdefault("JWT_SECRET", "test-only-jwt-secret-change-me-32-bytes")
# 测试密码为 test-password；散列使用 1000 次迭代，降低单测耗时
os.environ.setdefault("AUTH_DEMO_USERNAME", "demo")
os.environ.setdefault(
    "AUTH_DEMO_PASSWORD_HASH",
    "pbkdf2_sha256:1000:dGVzdC1zYWx0LTEyMzQ1Njc=:vGBP5W5DmAC/d1Zk+hTLjYcaARMMeM3tBacPJBeFQgI=",
)


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """每个用例前后各清一次配置缓存，避免用例之间互相影响。"""

    # 延迟导入：确保上面的环境变量先生效，再加载 app 包
    from app.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
