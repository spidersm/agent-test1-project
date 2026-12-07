"""应用配置。

设计原则：
1. 所有配置只从环境变量（以及本地 .env 文件）读取，代码里不出现硬编码的密钥；
2. 配置是强类型对象：类型错、取值范围错、组合关系错，都在启动时直接失败，
   而不是运行到一半才炸；
3. Key 按用途拆分（dev / staging / online / batch / standby），启动时按当前环境校验，
   缺哪把就明确报出哪一把（见计划文档 2.4 节）；
4. 密钥一律用 SecretStr 承载，打印、日志、异常信息里都不会出现明文。
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnv(StrEnum):
    """运行环境。不同环境对 Key 的要求不同。"""

    DEV = "dev"
    STAGING = "staging"
    PROD = "prod"
    TEST = "test"


# 每个环境必须具备的 Key 字段名。
# 新增环境时这里必须同步补上，否则校验会静默漏掉该环境。
_REQUIRED_KEYS: dict[AppEnv, tuple[str, ...]] = {
    AppEnv.DEV: ("deepseek_api_key_dev",),
    AppEnv.STAGING: ("deepseek_api_key_staging",),
    AppEnv.PROD: ("deepseek_api_key_online", "deepseek_api_key_batch", "deepseek_api_key_standby"),
    AppEnv.TEST: (),
}


class Settings(BaseSettings):
    """全部配置项。

    字段名小写，对应的环境变量名自动大写且大小写不敏感，
    例如字段 deepseek_api_key_dev 对应环境变量 DEEPSEEK_API_KEY_DEV。
    """

    model_config = SettingsConfigDict(
        env_file=".env",  # 本地开发读 .env；线上用真实环境变量覆盖
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # .env 里多出来的变量不影响启动
    )

    # ------------------------------ 应用 ------------------------------
    app_name: str = "agent-lab"
    app_version: str = "0.1.0"
    app_env: AppEnv = AppEnv.DEV
    app_debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ---------------------------- DeepSeek ---------------------------
    # DeepSeek 只提供对话接口，向量与重排走本地模型（计划 2.3）。
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"

    # 五把 Key 各司其职，哪个环境必须有哪些由 _REQUIRED_KEYS 决定
    deepseek_api_key_dev: SecretStr | None = None
    deepseek_api_key_staging: SecretStr | None = None
    deepseek_api_key_online: SecretStr | None = None
    deepseek_api_key_batch: SecretStr | None = None
    deepseek_api_key_standby: SecretStr | None = None

    # 超时单位：秒。三个值必须满足 TOTAL >= READ >= CONNECT，由校验器保证。
    deepseek_timeout_connect_s: float = Field(default=5.0, gt=0, le=30)
    deepseek_timeout_read_s: float = Field(default=60.0, gt=0, le=300)
    deepseek_timeout_total_s: float = Field(default=90.0, gt=0, le=600)
    deepseek_max_retries: int = Field(default=2, ge=0, le=5)

    @model_validator(mode="after")
    def _validate(self) -> Settings:
        """跨字段校验：数值关系 + 当前环境必需的 Key。"""

        # 1) 超时必须能"装下"：总超时 >= 读超时 >= 连接超时
        if self.deepseek_timeout_total_s < self.deepseek_timeout_read_s:
            raise ValueError("DEEPSEEK_TIMEOUT_TOTAL_S 不能小于 DEEPSEEK_TIMEOUT_READ_S")
        if self.deepseek_timeout_read_s < self.deepseek_timeout_connect_s:
            raise ValueError("DEEPSEEK_TIMEOUT_READ_S 不能小于 DEEPSEEK_TIMEOUT_CONNECT_S")

        # 2) 生产环境绝不能开调试
        if self.app_env is AppEnv.PROD and self.app_debug:
            raise ValueError("生产环境（APP_ENV=prod）必须关闭 APP_DEBUG")

        # 3) 当前环境缺哪把 Key，就报哪把
        missing = [
            name.upper() for name in _REQUIRED_KEYS[self.app_env] if _is_blank(getattr(self, name))
        ]
        if missing:
            raise ValueError(
                f"当前环境 APP_ENV={self.app_env.value} 缺少必需的配置项：{', '.join(missing)}"
            )

        return self

    @property
    def is_prod(self) -> bool:
        """是否生产环境。后续用它决定日志级别、是否开放 /docs 等。"""

        return self.app_env is AppEnv.PROD


def _is_blank(secret: SecretStr | None) -> bool:
    """空值判断：None 与空字符串都算缺失。

    .env 里写了 DEEPSEEK_API_KEY_DEV= 这种空值，等价于没写，必须报错。
    """

    if secret is None:
        return True
    return not secret.get_secret_value().strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内只构造一次配置对象（配置在启动后不应变化）。

    测试里用 get_settings.cache_clear() 重置缓存，模拟重新启动。
    """

    return Settings()
