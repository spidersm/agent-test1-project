"""pytest 全局配置。

必须在导入 app 之前把环境切成 test：
test 环境不校验真实 Key，这样 CI 和本地跑单测都不需要密钥。
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest

# 注意：这一行必须在任何 app 模块被导入之前执行
os.environ["APP_ENV"] = "test"


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    """每个用例前后各清一次配置缓存，避免用例之间互相影响。"""

    # 延迟导入：确保上面的环境变量先生效，再加载 app 包
    from app.core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
