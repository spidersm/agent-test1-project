"""应用入口的接口测试。

证明两件事：工厂能创建应用、根路径能返回当前环境。
用 with 语句启动 TestClient，才会真正触发 lifespan。
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app


def test_root_returns_app_info() -> None:
    """GET / 返回服务名、版本与环境，状态码 200。"""

    with TestClient(create_app()) as client:
        response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "agent-lab"
    assert body["env"] == "test"
