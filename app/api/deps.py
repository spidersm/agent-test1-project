# 文件：app/api/deps.py
"""接口层依赖。

职责：
    把 app.state 上的共享对象暴露成 FastAPI 依赖，方便测试替换。

边界：
    不做业务逻辑；不在依赖里创建连接池。

依赖：
    FastAPI 的 Request。
"""

from __future__ import annotations

from fastapi import Request

from app.core.errors import ServiceDegradedError
from app.llm.client import DeepSeekClient


def get_llm_client(request: Request) -> DeepSeekClient:
    """取出应用级的模型客户端。

    参数：
        request: 当前请求；从 request.app.state.llm_client 取。

    返回：
        DeepSeekClient 实例（进程内共享，带连接池）。

    异常：
        ServiceDegradedError: 应用启动时未初始化客户端（通常是生命周期没执行）。

    规则：
        测试里可以直接 `app.state.llm_client = FakeClient()` 替换，不需要起网络。
    """

    client: DeepSeekClient | None = getattr(request.app.state, "llm_client", None)
    if client is None:
        raise ServiceDegradedError("模型客户端未初始化")

    return client
