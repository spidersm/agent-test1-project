"""健康检查路由。

职责：
    /healthz 回答"进程还活着吗"；/readyz 回答"依赖都通吗"。

边界：
    不做鉴权（探针由编排系统调用）；不缓存检查结果；
    真实依赖检查在 0.3 接入后注册到 ReadinessRegistry。

依赖：
    app.core.health.ReadinessRegistry、app.core.errors.ServiceDegradedError。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.core.errors import ServiceDegradedError
from app.core.health import ReadinessRegistry

router = APIRouter(tags=["health"])


class LivenessOut(BaseModel):
    """存活检查的响应体。"""

    status: str = Field(description="固定为 ok，表示进程仍在运行")


class ReadinessOut(BaseModel):
    """就绪检查的响应体。"""

    status: str = Field(description="ready 表示全部依赖可用")
    checks: dict[str, str] = Field(description="每项依赖的检查结果，ok 或 error: 类型")


# @router.get(...)：FastAPI 装饰器，把函数注册为 GET 路由；
# summary 会显示在 OpenAPI 文档里，方便排查时知道每个探针的用途
@router.get("/healthz", response_model=LivenessOut, summary="存活检查")
async def healthz() -> LivenessOut:
    """返回进程存活状态。

    返回：
        {"status": "ok"}，永远 200。

    规则：
        不检查任何依赖——数据库挂了也要返回 200，
        否则编排系统会误判进程死亡并重启容器，把故障放大。
    """

    return LivenessOut(status="ok")


# @router.get(...)：同上，注册 /readyz 路由
@router.get("/readyz", response_model=ReadinessOut, summary="就绪检查")
async def readyz(request: Request) -> ReadinessOut:
    """检查依赖是否可用。

    参数：
        request: FastAPI 注入的请求对象；从 request.app.state.readiness 取注册表。

    返回：
        全部通过时返回 {"status": "ready", "checks": {...}}。

    异常：
        ServiceDegradedError: 任一检查失败时抛出，由全局处理器转成 503 统一响应。
    """

    registry: ReadinessRegistry = request.app.state.readiness
    results = await registry.run()

    # 只要有一项不是 ok，就整体判为未就绪
    failed = [name for name, result in results.items() if result != "ok"]
    if failed:
        raise ServiceDegradedError(
            "依赖未就绪",
            details={"failed": failed, "checks": results},
        )

    return ReadinessOut(status="ready", checks=results)
