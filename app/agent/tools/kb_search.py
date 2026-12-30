# 文件：app/agent/tools/kb_search.py
"""知识库检索工具：把 2.4 的 Retriever 包装成模型可调用的 kb_search。

职责：
    定义参数模型 KbSearchArgs 与注册函数 register_kb_search；
    用 ToolContext.owner_id 做权限过滤，检索后用紧凑 JSON 返回片段。

边界：
    不做回答生成与引用编号（2.5 的 RagAnswerer 负责）；不接受模型传 owner_id；
    不返回向量分数、重排分数等调参细节；不修改知识库。

依赖：
    pydantic、app.agent.tools.registry、app.rag.retriever。
"""

from __future__ import annotations

from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent.tools.registry import ToolContext, ToolRegistry, ToolTier
from app.rag.retriever import RetrievalFilter, Retriever

# 单次检索注入模型的上下文字符预算：够回答 1–2 个问题，又不至于把模型上下文撑满
KB_SEARCH_MAX_CONTEXT_CHARS: Final[int] = 3000
# 单个片段最多返回的字符数：超长片段截断，避免一个片段占满预算
KB_SEARCH_SNIPPET_CHARS: Final[int] = 600
# 允许按文档过滤的最大文档数：与 /v1/kb/query 的 doc_ids 上限保持一致
KB_SEARCH_MAX_DOC_IDS: Final[int] = 50
# kb_search 单次超时（秒）：首次调用要加载本地向量与重排模型，留足余量
KB_SEARCH_TIMEOUT_S: Final[float] = 30.0

_KB_SEARCH_DESCRIPTION: Final[str] = (
    "检索企业知识库（员工手册、报销、考勤等制度文档），返回最相关的若干资料片段。"
    "回答公司制度、流程、规定类问题时优先调用本工具；只读操作，不修改任何数据。"
    "没有命中时 results 为空，不要编造资料内容。"
)


class KbSearchArgs(BaseModel):
    """kb_search 的参数。

    Attributes:
        query: 要在知识库里检索的问题或关键词，去空白后不能为空。
        doc_ids: 可选，只在指定文档 ID 内检索；None 表示检索全部可访问文档。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(
        min_length=1,
        max_length=500,
        description="要检索的问题或关键词，用自然语言描述",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=KB_SEARCH_MAX_DOC_IDS,
        description="可选：只在这些文档 ID 内检索，最多 50 个",
    )

    @field_validator("query")
    @classmethod
    def _query_not_blank(cls, value: str) -> str:
        """拒绝纯空白查询并返回去空白后的查询。

        参数：
            value: 模型给的原始查询字符串。

        返回：
            去掉首尾空白后的查询。

        异常：
            ValueError: 去空白后为空时抛出，pydantic 会包装成参数校验错误。

        作用：
            避免拿空白字符串去打检索，提前在参数层暴露给模型。
        """

        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query 不能为空白")
        return cleaned

    @field_validator("doc_ids")
    @classmethod
    def _clean_doc_ids(cls, value: list[str] | None) -> list[str] | None:
        """对 doc_ids 逐项去空白并拒绝空白项。

        参数：
            value: 模型给的文档 ID 列表；None 表示不过滤。

        返回：
            去空白后的列表；输入为 None 时返回 None。

        异常：
            ValueError: 任一项去空白后为空时抛出。

        作用：
            与路由层 /v1/kb/query 的 doc_ids 校验口径保持一致。
        """

        if value is None:
            return None
        cleaned: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("doc_ids 不能包含空白值")
            cleaned.append(stripped)
        return cleaned


def register_kb_search(registry: ToolRegistry, retriever: Retriever) -> None:
    """把只读工具 kb_search 注册进注册表，并把检索器绑定进闭包。

    参数：
        registry: 目标工具注册表。
        retriever: 2.4 的检索器；实际执行时用它的 retrieve 方法。

    返回：
        无。

    异常：
        ValueError: 同名工具已注册或注册元数据非法时抛出（来自 ToolRegistry.tool）。
        TypeError: 处理器签名不符合注册表约定时抛出（本函数内签名固定，不会触发）。

    作用：
        依赖注入：检索器不进模型参数，模型只能决定 query 与 doc_ids。
    """

    # @registry.tool：装饰器工厂，会检查签名并从 KbSearchArgs 生成 JSON Schema；
    # 执行时机：调用本注册函数时立即执行，把处理器登记进注册表
    @registry.tool(
        name="kb_search",
        description=_KB_SEARCH_DESCRIPTION,
        tier=ToolTier.READ_ONLY,
        timeout_s=KB_SEARCH_TIMEOUT_S,
    )
    async def kb_search(args: KbSearchArgs, ctx: ToolContext) -> dict[str, Any]:
        """按当前用户权限检索知识库并返回紧凑结果。

        参数：
            args: 已通过 Pydantic 校验的检索参数。
            ctx: 执行上下文；owner_id 强制传给检索器做权限过滤。

        返回：
            {"query": 实际检索词, "results": [...], "count": 片段数}；
            没有命中时 results 为空列表、count 为 0。

        异常：
            AppError: 检索器抛出的服务异常（如向量库不可用），由注册表转成系统错误。

        作用：
            把 2.4 的 RetrievedChunk 压成模型需要的字段，并截断过长正文。
        """

        doc_ids = args.doc_ids
        filters = RetrievalFilter(doc_ids=tuple(doc_ids)) if doc_ids else None
        result = await retriever.retrieve(
            args.query,
            owner_id=ctx.owner_id,
            filters=filters,
            max_context_chars=KB_SEARCH_MAX_CONTEXT_CHARS,
        )
        items = [
            {
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "source": chunk.source,
                "page": chunk.page,
                "heading_path": list(chunk.heading_path),
                "text": chunk.text[:KB_SEARCH_SNIPPET_CHARS],
            }
            for chunk in result.chunks
        ]
        return {"query": result.query, "results": items, "count": len(items)}
