"""健康检查的接口测试。

覆盖三件事：
1. 存活检查永远 200，与依赖无关；
2. 没有注册检查时就绪检查为 200；
3. 注册一个必然失败的检查后，就绪检查返回 503 统一错误结构。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.core.health import ReadinessRegistry
from app.main import create_app


async def _fail() -> None:
    """必然失败的检查函数，模拟数据库不可用。"""

    raise ConnectionError("db down")


def test_healthz_always_ok() -> None:
    """存活检查不依赖任何外部组件。"""

    with TestClient(create_app()) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readyz_ok_without_checks() -> None:
    """0.2 阶段还没有真实依赖，注册表为空时应返回 ready。"""

    with TestClient(create_app()) as client:
        response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {}}


def test_readyz_503_when_check_fails() -> None:
    """任一检查失败，就绪检查必须返回 503，并指出失败的检查名。"""

    app = create_app()
    registry: ReadinessRegistry = app.state.readiness
    registry.register("fake_db", _fail)

    with TestClient(app) as client:
        response = client.get("/readyz")

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "SERVICE_DEGRADED"
    assert error["details"]["failed"] == ["fake_db"]
