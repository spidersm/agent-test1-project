# 文件：app/agent/tools/todo_create.py
"""待办创建工具：把模型提取的待办信息落成一条待办事项。

职责：
    定义参数模型 TodoCreateArgs、进程内存储 InMemoryTodoStore 与注册函数 register_todo_create；
    工具分级为 WRITE（有副作用），3.3 起在调用前由审批节点拦截。

边界：
    不写 MySQL（持久化与审计在 3.3）；不做提醒与定时调度；不接受模型传 owner_id；
    本步的存储重启即丢，只用于验证工具契约与调用链。

依赖：
    pydantic、标准库（asyncio / datetime / uuid）、app.agent.tools.registry。
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, date, datetime
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agent.tools.registry import ToolContext, ToolRegistry, ToolTier

# 待办标题最大长度：与 2.3 的 doc_id 量级一致，避免超长标题进入列表与日志
TODO_TITLE_MAX_CHARS: Final[int] = 200
# 备注最大长度：防止模型把整段对话塞进备注
TODO_NOTE_MAX_CHARS: Final[int] = 500
# todo_create 超时（秒）：本步只是内存写入，不需要长超时
TODO_CREATE_TIMEOUT_S: Final[float] = 5.0

_TODO_CREATE_DESCRIPTION: Final[str] = (
    "为用户创建一条待办事项。用户明确要求“记一下 / 创建待办 / 提醒我做某事”时调用；"
    "需要 title，可选 due_date（YYYY-MM-DD）、priority（low / medium / high）与 note。"
    "用户没说清要做什么时不要调用本工具，先追问。"
)

TodoPriority = Literal["low", "medium", "high"]


class TodoCreateArgs(BaseModel):
    """todo_create 的参数。

    Attributes:
        title: 待办标题，去空白后不能为空。
        due_date: 截止日期（YYYY-MM-DD）；用户没说就为 None。
        priority: 优先级 low / medium / high，默认 medium。
        note: 可选备注，去空白后为空串时归一为 None。
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(
        min_length=1,
        max_length=TODO_TITLE_MAX_CHARS,
        description="待办事项标题，一句话说清要做什么",
    )
    due_date: str | None = Field(
        default=None,
        description="截止日期，格式 YYYY-MM-DD；用户没说就留空",
    )
    priority: TodoPriority = Field(
        default="medium",
        description="优先级：low / medium / high，默认 medium",
    )
    note: str | None = Field(
        default=None,
        max_length=TODO_NOTE_MAX_CHARS,
        description="可选备注",
    )

    @field_validator("title")
    @classmethod
    def _title_not_blank(cls, value: str) -> str:
        """拒绝纯空白标题并返回去空白后的标题。

        参数：
            value: 模型给的原始标题。

        返回：
            去掉首尾空白后的标题。

        异常：
            ValueError: 去空白后为空时抛出。

        作用：
            让“帮我建个待办”这种没有内容的调用在参数层被挡下，便于模型追问用户。
        """

        cleaned = value.strip()
        if not cleaned:
            raise ValueError("title 不能为空白")
        return cleaned

    @field_validator("due_date")
    @classmethod
    def _due_date_valid(cls, value: str | None) -> str | None:
        """校验 due_date 是 YYYY-MM-DD 的有效日期。

        参数：
            value: 模型给的日期字符串或 None。

        返回：
            归一后的 ISO 日期字符串；None 原样返回。

        异常：
            ValueError: 格式不是 YYYY-MM-DD 或日期不存在（如 2026-02-30）时抛出。

        作用：
            把模型常见的日期错误变成可回传的业务错误，模型可换参数重试。
        """

        if value is None:
            return None
        cleaned = value.strip()
        try:
            parsed = date.fromisoformat(cleaned)
        except ValueError as exc:
            raise ValueError("due_date 必须是 YYYY-MM-DD 格式的有效日期") from exc
        return parsed.isoformat()

    @field_validator("note")
    @classmethod
    def _note_normalized(cls, value: str | None) -> str | None:
        """备注去空白，空串归一为 None。

        参数：
            value: 模型给的备注或 None。

        返回：
            去空白后的备注；空串返回 None。

        异常：
            无。

        作用：
            避免把空备注写进待办记录。
        """

        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class InMemoryTodoStore:
    """进程内待办存储：本步只验证工具契约，3.3 换成 MySQL 与审批审计。"""

    def __init__(self) -> None:
        """创建空存储。

        参数：
            无。

        返回：
            无（构造函数）。

        异常：
            无。

        作用：
            用 asyncio.Lock 串行化写入，保证并发工具调用下 ID 与记录一致。
        """

        self._lock = asyncio.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    async def create(self, *, owner_id: str, args: TodoCreateArgs) -> dict[str, Any]:
        """创建一条待办并返回完整字段。

        参数：
            owner_id: 归属用户，来自 ToolContext，不能由模型指定。
            args: 已校验的待办参数。

        返回：
            新待办的副本字典
            （id / owner_id / title / due_date / priority / note / status / created_at）。

        异常：
            无。

        作用：
            生成 todo- 前缀的可读 ID，记录创建时间（UTC ISO 字符串）。
        """

        todo_id = f"todo-{uuid.uuid4().hex[:12]}"
        item: dict[str, Any] = {
            "id": todo_id,
            "owner_id": owner_id,
            "title": args.title,
            "due_date": args.due_date,
            "priority": args.priority,
            "note": args.note,
            "status": "pending",
            "created_at": datetime.now(UTC).isoformat(),
        }
        async with self._lock:
            self._items[todo_id] = item
        return dict(item)

    async def list_for_owner(self, owner_id: str) -> list[dict[str, Any]]:
        """列出某用户的全部待办（按创建顺序）。

        参数：
            owner_id: 用户 ID。

        返回：
            该用户的待办副本列表；没有待办时为空列表。

        异常：
            无。

        作用：
            测试与冒烟脚本用来核对工具确实写入，并验证不同用户互相隔离。
        """

        async with self._lock:
            return [dict(item) for item in self._items.values() if item["owner_id"] == owner_id]


def register_todo_create(registry: ToolRegistry, store: InMemoryTodoStore) -> None:
    """把有副作用的工具 todo_create 注册进注册表，并注入存储。

    参数：
        registry: 目标工具注册表。
        store: 待办存储；本步为 InMemoryTodoStore。

    返回：
        无。

    异常：
        ValueError: 同名工具已注册或注册元数据非法时抛出。

    作用：
        工具分级标记为 WRITE，3.3 的审批节点据此在调用前中断并要求人工确认。
    """

    # @registry.tool：登记工具并从 TodoCreateArgs 生成 JSON Schema；
    # 执行时机：调用本注册函数时立即执行
    @registry.tool(
        name="todo_create",
        description=_TODO_CREATE_DESCRIPTION,
        tier=ToolTier.WRITE,
        timeout_s=TODO_CREATE_TIMEOUT_S,
    )
    async def todo_create(args: TodoCreateArgs, ctx: ToolContext) -> dict[str, Any]:
        """为当前用户创建一条待办。

        参数：
            args: 已通过 Pydantic 校验的待办参数。
            ctx: 执行上下文；owner_id 决定待办归属。

        返回：
            {"todo": 待办完整字段}。

        异常：
            无；存储异常（当前为内存操作）会由注册表兜底转成系统错误。

        作用：
            只负责写入并回传创建结果，审批与持久化留给后续步骤。
        """

        created = await store.create(owner_id=ctx.owner_id, args=args)
        return {"todo": created}
