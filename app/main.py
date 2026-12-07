"""FastAPI 应用入口。

本步（0.1）只做三件事：读取配置、创建应用、暴露一个能证明"跑起来了"的接口。
日志规范在第 0.2 步替换为 structlog，健康检查与统一错误响应也在第 0.2 步加入，
trace 在第 0.4 步接入。这里刻意保持最小，避免一次写太多看不懂。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


class AppInfo(BaseModel):
    """根路径返回体：最直接的"服务还活着"证明。"""

    name: str
    version: str
    env: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """应用生命周期。

    启动时：把配置挂到 app.state（后续依赖注入从这里取），并打印一次运行环境。
    关闭时：留一条日志，方便确认优雅停机是否生效。
    """

    settings: Settings = app.state.settings
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,  # 覆盖 uvicorn 默认的 root handler，避免日志重复
    )
    logger.info(
        "应用启动 name=%s env=%s version=%s",
        settings.app_name,
        settings.app_env.value,
        settings.app_version,
    )
    yield
    logger.info("应用关闭")


def create_app() -> FastAPI:
    """应用工厂。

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
    application.state.settings = settings

    @application.get("/", response_model=AppInfo, summary="服务信息")
    async def read_root() -> AppInfo:
        return AppInfo(
            name=settings.app_name,
            version=settings.app_version,
            env=settings.app_env.value,
        )

    return application


# uvicorn 的入口：uv run uvicorn app.main:app --reload
app = create_app()
