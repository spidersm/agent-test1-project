# 文件：app/infra/qdrant.py
"""Qdrant 异步客户端。

职责：
    构造 AsyncQdrantClient，并提供 collection 列表查询作为就绪检查。

边界：
    不创建 collection、不做向量检索（2.2、2.4 再实现）。

依赖：
    qdrant-client、Settings。
"""

from __future__ import annotations

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings


def create_qdrant(settings: Settings) -> AsyncQdrantClient:
    """创建 Qdrant 异步客户端。

    参数：
        settings: 应用配置，提供 url 与可选 api_key。

    返回：
        AsyncQdrantClient；构造时不建立连接。

    规则：
        api_key 为空时传 None，不要传空字符串——空字符串会被当作无效密钥发送。
    """

    api_key = (
        settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key is not None else ""
    )

    return AsyncQdrantClient(
        url=settings.qdrant_url,
        api_key=api_key or None,
        timeout=5,
    )


async def check_qdrant(client: AsyncQdrantClient) -> None:
    """就绪检查：拉取 collection 列表。

    参数：
        client: 应用共享的 Qdrant 客户端。

    返回：
        无。能返回列表即代表 Qdrant 可用。

    异常：
        Exception: 连不上或超时，由 ReadinessRegistry 捕获。
    """

    await client.get_collections()
