"""FastAPI 应用入口。

职责：
    读取配置、装配中间件与异常处理器、创建依赖客户端与用量仓库、
    装配 Agent 图（工具注册表、审计仓库、长期记忆、官方 Redis 8 检查点）、
    注册就绪检查、初始化追踪、挂载路由、管理生命周期（含优雅停机）。
边界：
    不写业务逻辑；不建立数据库连接（客户端是惰性的，生命周期里只做必要的建表）。
依赖：
    app.core.*、app.infra.*、app.observability.*、app.middleware.*、app.resilience.*、
    app.api.routes.*、app.agent.*、app.llm.usage_store、app.models。
"""

# 让 Python 3.7～3.10 下的类型注解全部变成惰性字符串，从而避免：
#   1. 循环导入（A 引用 B，B 又引用 A）；
#   2. 运行时计算类型带来的性能开销。
# 在 Python 3.11+ 这是默认行为，加这一行只是为了向下兼容。
from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
from functools import partial
from urllib.parse import quote

from fastapi import FastAPI
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from pydantic import BaseModel

from app.agent.approval import AuditStore
from app.agent.graph import build_agent_graph
from app.agent.memory import UserMemoryService
from app.agent.tools.kb_search import register_kb_search
from app.agent.tools.registry import ToolRegistry
from app.agent.tools.todo_create import InMemoryTodoStore, register_todo_create
from app.api.routes.agent import router as agent_router
from app.api.routes.auth import router as auth_router
from app.api.routes.chat import router as chat_router
from app.api.routes.health import router as health_router
from app.api.routes.kb import router as kb_router
from app.api.routes.usage import router as usage_router
from app.core.config import AppEnv, Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.health import ReadinessRegistry
from app.core.logging import configure_logging, get_logger
from app.infra.mysql import check_mysql, create_mysql_engine
from app.infra.qdrant import check_qdrant, create_qdrant
from app.infra.redis import check_redis, create_redis
from app.llm.client import DeepSeekClient
from app.llm.keyring import KeyPurpose
from app.llm.usage_store import UsageStore
from app.middleware.request_id import RequestIDMiddleware
from app.models import Base
from app.observability.tracing import instrument_sqlalchemy, setup_tracing
from app.rag.answer import RagAnswerer
from app.rag.embedder import FastEmbedder
from app.rag.indexer import Indexer
from app.rag.reranker import FastReranker
from app.rag.retriever import LLMQueryRewriter, Retriever
from app.resilience.breaker import CircuitBreaker
from app.resilience.drain import DrainController
from app.resilience.lease import StreamLeaseManager
from app.resilience.rate_limit import SlidingWindowRateLimiter

logger = get_logger(__name__)


class AppInfo(BaseModel):
    """根路径返回体：最直接的"服务还活着"证明。"""

    name: str
    version: str
    env: str


def _rag_key_purpose(settings: Settings) -> KeyPurpose:
    """按运行环境选择 RAG 在线调用使用的 Key 用途。

    参数：
        settings: 应用配置，提供 app_env。

    返回：
        dev 环境用 DEV（学习期只开 dev 与 prod-batch），staging 用 STAGING，
        其余用 ONLINE。

    副作用：
        1.1 的取 Key 规则是“指定用途缺失时退回 standby”；学习期没有 online
        与 standby，直接传 ONLINE 会因没有可用 Key 而失败。
    """

    if settings.app_env is AppEnv.DEV:
        return KeyPurpose.DEV
    if settings.app_env is AppEnv.STAGING:
        return KeyPurpose.STAGING
    return KeyPurpose.ONLINE


# 新增检查点 URL 函数
def _agent_redis_url(settings: Settings) -> str:
    """构造官方 AsyncRedisSaver 使用的 Redis URL。

    参数：
        settings: 应用配置，提供 redis_host / redis_port / redis_password / redis_db。

    返回：
        redis://[:password@]host:port/db 形式的 URL；密码为空时省略认证段。

    异常：
        无。

    作用：
        检查点与业务共用同一个 Redis 库（键前缀为 checkpoint*，互不冲突）；
        返回值可能含密码，只传给 saver，禁止打印或写日志。
    """

    password = settings.redis_password.get_secret_value()
    auth = f":{quote(password, safe='')}@" if password else ""
    return f"redis://{auth}{settings.redis_host}:{settings.redis_port}/{settings.redis_db}"


# @asynccontextmanager负责将async def函数包装成「异步上下文管理器」。
# 不加这个装饰器，lifespan接收的会是一个异步上下文管理器对象，而非所需的async def函数
# @asynccontextmanager：把"启动前 / 关闭后"的两段逻辑包成异步上下文管理器；
# 执行时机：FastAPI 在开始接收请求前调用 yield 之前的部分，进程收到关闭信号后执行 yield 之后的部分
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """应用生命周期。

    参数：
        app: FastAPI 实例；从 app.state.settings 取配置。
    返回：
        异步上下文管理器（yield 前为启动逻辑，yield 后为关闭逻辑）。

    副作用：
        - 启动：初始化日志、创建依赖客户端与模型客户端、必要时建表、注册就绪检查、
                给引擎挂 SQL 埋点、创建限流器/熔断器/租约/停机控制器/用量仓库，
                并装配 Agent 图与 Redis 8 检查点；
        - 关闭：先 drain 等在途流结束，再按创建的逆序释放客户端与检查点连接，
                避免连接泄漏，并 flush 追踪数据。
    启动时：把配置挂到 app.state（后续依赖注入从这里取），初始化全局日志管道，并打印一次运行环境。
    关闭时：留一条日志，方便确认优雅停机是否生效。

    AsyncGenerator-异步生成器
        第一个 None 表示 yield 出去的值是 None（即只做暂停，不产出数据）；
        第二个 None 表示外界不能通过 .asend() 往生成器里发东西。
    """

    settings: Settings = app.state.settings

    # 日志必须在启动最早期配置，保证后续所有启动日志都是 JSON 格式
    configure_logging(settings)

    # 三个客户端都是惰性的：这里只是构造对象，不会产生网络连接
    app.state.mysql = create_mysql_engine(settings)
    app.state.redis = create_redis(settings)
    app.state.qdrant = create_qdrant(settings)

    # 本步用 create_all 自动建表；test 环境不依赖外部数据库，跳过。
    # 上生产前应改为发布期迁移任务，避免"启动即要求数据库可用"。
    if settings.app_env is not AppEnv.TEST:
        async with app.state.mysql.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)

    # 模型客户端同样惰性：内部只建连接池，第一次调用才连
    app.state.llm_client = DeepSeekClient(settings)

    # RAG 组件：本地模型懒加载（构造不下载、不推理），第一次检索/重排才加载
    rag_purpose = _rag_key_purpose(settings)
    app.state.rag_embedder = FastEmbedder()
    app.state.rag_reranker = FastReranker()
    app.state.rag_indexer = Indexer(
        app.state.qdrant,
        app.state.rag_embedder,
        collection_name=settings.rag_collection_name,
    )
    app.state.rag_retriever = Retriever(
        app.state.qdrant,
        app.state.rag_embedder,
        app.state.rag_reranker,
        collection_name=settings.rag_collection_name,
        recall_top_k=settings.rag_recall_top_k,
        rerank_top_k=settings.rag_rerank_top_k,
        relevance_threshold=settings.rag_relevance_threshold,
        rewriter=LLMQueryRewriter(app.state.llm_client, purpose=rag_purpose),
    )
    app.state.rag_answerer = RagAnswerer(
        app.state.rag_retriever,
        app.state.llm_client,
        purpose=rag_purpose,
    )

    # 韧性组件：熔断器、并发租约、停机控制器
    app.state.breaker = CircuitBreaker(
        window_s=settings.breaker_window_s,
        min_requests=settings.breaker_min_requests,
        failure_rate=settings.breaker_failure_rate,
        open_s=settings.breaker_open_s,
        half_open_probes=settings.breaker_half_open_probes,
    )
    app.state.leases = StreamLeaseManager(
        app.state.redis,
        per_user=settings.stream_lease_per_user,
        global_limit=settings.stream_lease_global,
        ttl_s=settings.stream_lease_ttl_s,
    )
    app.state.drain = DrainController(timeout_s=settings.drain_timeout_s)
    # 按分钟限流与按请求落库的用量仓库
    app.state.rate_limiter = SlidingWindowRateLimiter(
        app.state.redis,
        limit=settings.rate_limit_requests,
        window_s=settings.rate_limit_window_s,
    )
    app.state.usage_store = UsageStore(app.state.mysql)

    # 装配 Agent 图与检查点
    # 审批审计与长期记忆：引擎 / 客户端都是惰性的，构造不产生 IO
    app.state.agent_audit = AuditStore(app.state.mysql)
    app.state.agent_memory = UserMemoryService(
        app.state.mysql,
        app.state.qdrant,
        app.state.rag_embedder,
        collection_name=settings.agent_memory_collection,
        top_k=settings.agent_memory_top_k,
    )

    # Agent 工具注册表：只读 kb_search + 写操作 todo_create（todo 目前仍是进程内存储）
    tool_registry = ToolRegistry()
    register_kb_search(tool_registry, app.state.rag_retriever)
    app.state.todo_store = InMemoryTodoStore()
    register_todo_create(tool_registry, app.state.todo_store)
    app.state.tool_registry = tool_registry

    # Agent 检查点：官方 AsyncRedisSaver 依赖 Redis 8 内置的 RedisJSON 与 RediSearch；
    # AsyncExitStack 负责停机时按逆序关闭 saver 自己创建的 Redis 连接
    agent_exit_stack = AsyncExitStack()
    app.state.agent_exit_stack = agent_exit_stack
    if settings.app_env is not AppEnv.TEST:
        checkpointer = await agent_exit_stack.enter_async_context(
            AsyncRedisSaver.from_conn_string(
                _agent_redis_url(settings),
                ttl={
                    "default_ttl": settings.agent_checkpoint_ttl_minutes,
                    "refresh_on_read": True,
                },
            )
        )
        app.state.agent_graph = build_agent_graph(
            tool_registry,
            app.state.llm_client,
            checkpointer=checkpointer,
            audit_store=app.state.agent_audit,
            purpose=rag_purpose,
            max_steps=settings.agent_max_steps,
        )

    # SQL 埋点必须等引擎创建之后再挂
    tracer_provider = app.state.tracer_provider
    if tracer_provider is not None:
        instrument_sqlalchemy(tracer_provider, app.state.mysql)

    # test 环境不注册真实依赖检查：单测不依赖外部服务，CI 也不需要起中间件
    if settings.app_env is not AppEnv.TEST:
        registry: ReadinessRegistry = app.state.readiness
        # partial 把"带参数的检查函数"包装成"无参协程函数"，符合 CheckFunc 签名
        registry.register("mysql", partial(check_mysql, app.state.mysql))
        registry.register("redis", partial(check_redis, app.state.redis))
        registry.register("qdrant", partial(check_qdrant, app.state.qdrant))

    logger.info(
        "应用启动",
        env=settings.app_env.value,
        version=settings.app_version,
        debug=settings.app_debug,
    )
    # 暂停生命周期函数，将控制权交还给 FastAPI 框架
    # 然后FastAPI 开始接受 HTTP 请求，直到收到终止信号，FastAPI 开始优雅关闭
    # 然后执行下面 [唯一目的：分割启动和关闭]
    yield

    # 优雅停机第一步：停止接收新流，等在途流结束（最多 drain_timeout_s）
    drained = await app.state.drain.drain()
    logger.info("drain_finished", drained=drained, active=app.state.drain.active)

    # 逆序释放：后创建的先关，避免关闭过程中的调用依赖已关闭的资源
    await app.state.agent_exit_stack.aclose()
    await app.state.llm_client.aclose()
    await app.state.qdrant.close()
    await app.state.redis.aclose()
    await app.state.mysql.dispose()

    # 关闭追踪：flush 缓冲区里的 span，再停导出线程
    if tracer_provider is not None:
        tracer_provider.shutdown()

    logger.info("应用关闭")


def create_app() -> FastAPI:
    """应用工厂。

    返回：
        已完成中间件、异常处理器、路由装配的 FastAPI 实例、就绪注册表、追踪装配的实例。
    效果：
        无文件或网络 IO；配置对象从缓存读取，重复调用返回同一份配置。
        追踪启用时会向 FastAPI 注入一层中间件，并修改全局 tracer provider。
    规则：
        中间件在路由之前注册
        异常处理器必须在应用开始接收请求前注册完毕，否则不会生效

    副作用：
        追踪启用时会向 FastAPI 注入一层中间件，并修改全局 tracer provider。

    用工厂而不是直接写模块级 app，有两个好处：
    1. 测试可以为每类场景创建独立的应用实例；
    2. 配置在创建时读取一次，出错立刻暴露，而不是等到第一个请求。
    """

    settings = get_settings()

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    # 把配置和就绪注册表挂到 app.state，请求处理函数通过 request.app.state 取用
    application.state.settings = settings
    application.state.readiness = ReadinessRegistry()

    # 中间件：请求进入时先分配 request_id，后续日志与错误响应都能带上它
    application.add_middleware(RequestIDMiddleware)

    # 全局异常处理器：4xx / 5xx 统一结构
    register_exception_handlers(application)

    # 探针路由
    application.include_router(health_router)
    # 鉴权路由
    application.include_router(auth_router)
    # 用量路由
    application.include_router(usage_router)
    # 对话路由
    application.include_router(chat_router)
    # 知识库路由
    application.include_router(kb_router)
    # Agent路由
    application.include_router(agent_router)

    # 追踪必须在应用开始接收请求前初始化：instrument_app 会给应用加中间件。
    # 放在最后注册，让它成为最外层中间件，span 才能覆盖整个请求。
    application.state.tracer_provider = setup_tracing(application, settings)

    @application.get("/", response_model=AppInfo, summary="服务信息")
    async def read_root() -> AppInfo:
        """返回服务基本信息。

        返回：
            服务名、版本、当前环境。
        副作用：
            写一条 info 日志，用于验证日志与 trace 的 trace_id 是否一致。
        """
        # 根路径增加一条日志
        logger.info("root_requested", env=settings.app_env.value)

        return AppInfo(
            name=settings.app_name,
            version=settings.app_version,
            env=settings.app_env.value,
        )

    return application


# uvicorn 的入口：uv run uvicorn app.main:app --reload
app = create_app()
