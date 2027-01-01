"""应用配置。

设计原则：
1. 所有配置只从环境变量（以及本地 .env 文件）读取，代码里不出现硬编码的密钥；
2. 配置是强类型对象：类型错、取值范围错、组合关系错，都在启动时直接失败；
3. Key 按用途拆分（dev / staging / online / batch / standby），启动时按当前环境校验；
4. 密钥一律用 SecretStr 承载，打印、日志、异常信息里都不会出现明文。

边界：
    不读数据库、不读远程配置中心；配置只来自环境变量与 .env。
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppEnv(StrEnum):
    """运行环境。不同环境对 Key 与密码的要求不同。"""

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

# JWT密钥最小长度
# HS256 的密钥来自随机字节而不是人类口令；32 字符是下限，不是“建议值”。
_JWT_SECRET_MIN_CHARS = 32


class Settings(BaseSettings):
    """全部配置项。

    字段名小写，对应的环境变量名自动大写且大小写不敏感，
    例如字段 mysql_host 对应环境变量 MYSQL_HOST。
    """

    model_config = SettingsConfigDict(
        env_file=".env",  # 本地开发读 .env；线上用真实环境变量覆盖
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # .env 里多出来的变量（如 MYSQL_ROOT_PASSWORD）不影响启动
    )

    # ------------------------------ 应用 ------------------------------
    app_name: str = "agent-lab"
    app_version: str = "0.4.0"
    app_env: AppEnv = AppEnv.DEV
    app_debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # ---------------------------- DeepSeek ---------------------------
    # DeepSeek 只提供对话接口，向量与重排走本地模型（计划 2.3）。
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-flash"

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

    # ------------------------------ MySQL ----------------------------
    mysql_host: str = "127.0.0.1"
    mysql_port: int = Field(default=3306, ge=1, le=65535)
    mysql_user: str = "agent"
    mysql_password: SecretStr = SecretStr("")
    mysql_database: str = "agent_lab"
    # 连接池大小：每个 worker 一份，调大前先算 "worker 数 × 池大小 < 数据库 max_connections"
    mysql_pool_size: int = Field(default=10, ge=1, le=50)

    # ------------------------------ Redis ----------------------------
    redis_host: str = "127.0.0.1"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_password: SecretStr = SecretStr("")
    redis_db: int = Field(default=0, ge=0, le=15)

    # ------------------------------ Qdrant ---------------------------
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None

    # ---------------------------- 对话上下文 --------------------------
    # 一次请求最多带多少 token 的历史（含 system 与最新问题）
    chat_context_tokens: int = Field(default=6000, ge=500, le=60000)
    # 单个会话最多保留多少条消息（防止 List 无限增长）
    chat_history_messages: int = Field(default=40, ge=2, le=200)
    # 会话 TTL（秒），默认 24 小时；到期后上下文自然丢失
    chat_session_ttl_s: int = Field(default=86400, ge=60, le=2592000)

    # ------------------------------ 鉴权 ------------------------------
    # HS256 共享密钥；本步只有 agent-lab 一个签发方和校验方
    jwt_secret: SecretStr = SecretStr("")
    # 只允许 HS256，避免算法降级（例如把 alg 改成 none）
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_access_ttl_minutes: int = Field(default=60, ge=1, le=1440)
    jwt_issuer: str = Field(default="agent-lab", min_length=1, max_length=128)
    jwt_audience: str = Field(default="agent-lab-api", min_length=1, max_length=128)
    # 本步只有一个演示账号；用户名会进入 Redis 键与 usage 行，限制字符集避免键歧义
    auth_demo_username: str = Field(
        default="demo",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    # 只保存 PBKDF2 散列，不保存、不记录明文密码
    auth_demo_password_hash: SecretStr = SecretStr("")

    # ------------------------------ 限流 ------------------------------
    # 每个用户在一个滑动窗口内最多发起的聊天请求数
    rate_limit_requests: int = Field(default=20, ge=1, le=10000)
    rate_limit_window_s: int = Field(default=60, ge=1, le=3600)

    # 新增熔断租约与停机配置
    # ------------------------------ 韧性 ------------------------------
    # 熔断：只统计已完成的上游结果，样本足够且失败率严格超过阈值才打开
    # breaker_failure_threshold: int = Field(default=10, ge=1, le=1000)  # 失败阈值
    breaker_window_s: int = Field(default=20, ge=1, le=300)  # 窗口，统计最近 20 秒
    breaker_min_requests: int = Field(default=20, ge=1, le=10000)  # 窗口内请求数低于此数字不触发
    breaker_failure_rate: float = Field(default=0.5, gt=0.0, le=1.0)  # 触发失败率
    breaker_open_s: int = Field(default=30, ge=1, le=600)  # 打开时长，30 秒内全部快速失败
    breaker_half_open_probes: int = Field(default=3, ge=1, le=10)  # 连续成功 3 次才闭合
    # SSE 并发租约：单用户与全局同时在线流的上限
    stream_lease_per_user: int = Field(default=3, ge=1, le=100)
    stream_lease_global: int = Field(default=200, ge=1, le=10000)
    # 租约 TTL：进程崩溃后靠它自动释放
    stream_lease_ttl_s: int = Field(default=90, ge=10, le=600)
    # 优雅停机最多等多久
    drain_timeout_s: int = Field(default=30, ge=1, le=300)

    # ----------------------------- 可观测 ----------------------------
    # 总开关：没有 Langfuse 账号时设为 false，应用照常运行，只是不产生 trace
    otel_enabled: bool = True
    otel_service_name: str = "agent-lab"
    # Langfuse Cloud 的 OTLP 入口；5.4 自托管时改成 http://langfuse-web:3000/api/public/otel
    otel_exporter_otlp_endpoint: str = "https://cloud.langfuse.com/api/public/otel/v1/traces"
    # 头部采样比：开发 1.0，生产 0.1
    otel_sample_ratio: float = Field(default=1.0, gt=0.0, le=1.0)
    langfuse_public_key: SecretStr = SecretStr("")
    langfuse_secret_key: SecretStr = SecretStr("")

    # ------------------------ 知识库摄取 / Celery --------------------
    # 队列与结果使用独立 Redis 库，不能与 app 的 redis_db 混用。
    celery_broker_db: int = Field(default=1, ge=0, le=15)
    celery_result_db: int = Field(default=2, ge=0, le=15)
    # Qdrant collection 名；建库后不要随意改，否则旧数据留在旧集合。
    rag_collection_name: str = Field(default="rag_chunks", min_length=1, max_length=64)
    # API 与 worker 必须挂载同一份共享存储；相对路径以进程工作目录为基准。
    kb_upload_dir: str = Field(default="var/kb_uploads", min_length=1)
    # 单文件上限 50 MiB；流式上传过程中超限即拒绝，不把整个文件读进内存。
    kb_max_upload_bytes: int = Field(default=50 * 1024 * 1024, ge=1, le=2 * 1024 * 1024 * 1024)
    # 流式写盘分片大小 1 MiB。
    kb_upload_chunk_bytes: int = Field(default=1024 * 1024, ge=65536, le=8 * 1024 * 1024)
    # 任务状态在 Redis 中保留 7 天。
    kb_task_status_ttl_s: int = Field(default=604800, ge=300, le=2592000)
    # 摄取任务最多重试 3 次；重试间隔起点 5 秒，按指数退避。
    ingest_max_retries: int = Field(default=3, ge=0, le=10)
    ingest_retry_backoff_s: float = Field(default=5.0, gt=0, le=600)
    # 软超时让任务有机会清理，硬超时必须严格大于软超时。
    ingest_soft_time_limit_s: int = Field(default=1800, ge=30, le=7200)
    ingest_time_limit_s: int = Field(default=1900, ge=60, le=7200)
    # Celery worker 并发进程数；CPU 推理与 API 共享机器时不要开太大。
    ingest_worker_concurrency: int = Field(default=2, ge=1, le=16)

    # ------------------------- 检索与重排 ---------------------------
    # 向量召回条数：先多召回再由重排精排；太小漏召回，太大拖慢 CPU 重排。
    rag_recall_top_k: int = Field(default=20, ge=1, le=100)
    # 重排后进入上下文的条数。
    rag_rerank_top_k: int = Field(default=5, ge=1, le=20)
    # 相关概率阈值（sigmoid 后）：低于它视为“无相关内容”；靠评测集调整。
    rag_relevance_threshold: float = Field(default=0.30, gt=0.0, lt=1.0)

    # FASTEMBED缓存目录
    fastembed_cache_path: str = Field(default=".cache/fastembed", min_length=1)

    # ------------------------------ Agent ------------------------------
    # 单轮最多决策步数：总纲项目 C“单轮最多 6 步，超限有兜底”。
    agent_max_steps: int = Field(default=6, ge=1, le=20)
    # 检查点 TTL（分钟）：默认 7 天；总纲要求中断 10 分钟后仍可恢复，留足余量。
    agent_checkpoint_ttl_minutes: int = Field(default=10080, ge=10, le=43200)
    # 长期记忆召回条数：偏好是短句，3 条足够，太多会挤占上下文。
    agent_memory_top_k: int = Field(default=3, ge=1, le=10)
    # 长期记忆向量集合名：建库后不要随意改，否则旧偏好留在旧集合。
    agent_memory_collection: str = Field(default="agent_user_memory", min_length=1, max_length=64)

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

        # 3) 生产环境必须给依赖设置密码：空密码的数据库在公网等同于门户大开
        if self.app_env is AppEnv.PROD:
            if _is_blank(self.mysql_password):
                raise ValueError("生产环境必须设置 MYSQL_PASSWORD")
            if _is_blank(self.redis_password):
                raise ValueError("生产环境必须设置 REDIS_PASSWORD")

        # 4) 生产环境必须给 Langfuse 密钥：否则打开 otel 却把 trace 全发到 401
        if self.app_env is AppEnv.PROD and self.otel_enabled:
            if _is_blank(self.langfuse_public_key):
                raise ValueError("生产环境必须设置 LANGFUSE_PUBLIC_KEY")
            if _is_blank(self.langfuse_secret_key):
                raise ValueError("生产环境必须设置 LANGFUSE_SECRET_KEY")

        # 5) 当前环境缺哪把 Key，就报哪把
        missing = [
            name.upper() for name in _REQUIRED_KEYS[self.app_env] if _is_blank(getattr(self, name))
        ]
        if missing:
            raise ValueError(
                f"当前环境 APP_ENV={self.app_env.value} 缺少必需的配置项：{', '.join(missing)}"
            )

        # 6) 鉴权配置不允许为空，也不允许用人类口令充当 HS256 密钥
        if len(self.jwt_secret.get_secret_value()) < _JWT_SECRET_MIN_CHARS:
            raise ValueError(f"JWT_SECRET 至少需要 {_JWT_SECRET_MIN_CHARS} 个字符")
        if _is_blank(self.auth_demo_password_hash):
            raise ValueError("必须设置 AUTH_DEMO_PASSWORD_HASH")

        # 校验 Celery 参数
        # 7) Celery 三个 Redis 库必须互不混用；硬超时必须大于软超时
        if len({self.redis_db, self.celery_broker_db, self.celery_result_db}) != 3:
            raise ValueError("REDIS_DB、CELERY_BROKER_DB、CELERY_RESULT_DB 必须使用三个不同的库")
        if self.ingest_time_limit_s <= self.ingest_soft_time_limit_s:
            raise ValueError("INGEST_TIME_LIMIT_S 必须大于 INGEST_SOFT_TIME_LIMIT_S")

        # 8) 重排条数不能超过召回条数，否则永远凑不满
        if self.rag_rerank_top_k > self.rag_recall_top_k:
            raise ValueError("RAG_RERANK_TOP_K 不能大于 RAG_RECALL_TOP_K")

        return self

    @property
    def is_prod(self) -> bool:
        """是否生产环境。后续用它决定日志级别、是否开放 /docs 等。"""

        return self.app_env is AppEnv.PROD


def _is_blank(secret: SecretStr | None) -> bool:
    """空值判断：None 与空字符串都算缺失。

    参数：
        secret: 待判断的密钥字段。

    返回：
        缺失返回 True，否则 False。
    .env 里写了 DEEPSEEK_API_KEY_DEV= 这种空值，等价于没写，必须报错。
    """

    if secret is None:
        return True
    return not secret.get_secret_value().strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内只构造一次配置对象（配置在启动后不应变化）。

    返回：
        Settings 单例。

    副作用：
        第一次调用会读取环境变量与 .env；后续调用直接返回缓存。
        测试里用 get_settings.cache_clear() 重置。

    测试里用 get_settings.cache_clear() 重置缓存，模拟重新启动。
    """

    return Settings()
