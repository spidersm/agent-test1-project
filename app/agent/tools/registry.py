# 文件：app/agent/tools/registry.py
"""工具注册表：把函数登记成模型可调用的工具，并执行模型发起的工具调用。

职责：
    1) 用装饰器登记工具（名称、描述、分级、超时），从参数 Pydantic 模型自动生成 JSON Schema；
    2) 把注册表导出为 OpenAI/DeepSeek function calling 的 tools 列表；
    3) 解析并二次校验模型给的参数，按超时执行，把结果归一成三种状态回传模型；
    4) 限制单轮回复最多执行的工具调用次数，并打 tool.call span。

边界：
    不做 Agent 循环与步数熔断（3.2 的图负责）；不做人工审批拦截（3.3 按 tier 在调用前中断）；
    不访问模型、数据库或向量库（具体依赖由各工具模块在注册时注入）。

依赖：
    pydantic、openai.types.chat（tool 消息类型）、opentelemetry-api、app.core.logging、
    app.llm.client.ToolCall。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, TypeVar, cast, get_type_hints

from openai.types.chat import ChatCompletionToolMessageParam
from opentelemetry import trace
from pydantic import BaseModel, ValidationError

from app.core.logging import get_logger
from app.llm.client import ToolCall

logger = get_logger(__name__)
# 同一个 tracer 可创建多个 span；provider 未初始化时是 no-op
_tracer = trace.get_tracer(__name__)

# 单轮模型回复里最多执行几个工具调用：防止一次回复刷出大量调用把时延和成本打爆；
# 超出部分不执行，直接把错误结果回传模型收敛（整轮步数上限在 3.2 的图上另算）。
MAX_CALLS_PER_TURN: Final[int] = 4
# 工具默认单次执行超时（秒）：个别工具通过 timeout_s 覆盖，超时按 system_error 回传。
DEFAULT_TIMEOUT_S: Final[float] = 10.0
# 工具名格式：小写字母开头，只含小写字母、数字、下划线；与 OpenAI function name 约束一致
_TOOL_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
# 工具描述最大长度：描述会随每次请求发给模型，过长会挤占上下文并增加成本
_MAX_DESCRIPTION_CHARS: Final[int] = 500
# 参数校验错误最多回传模型几条：只列前几条足够让模型改参数，避免错误消息过长
_MAX_VALIDATION_ERRORS: Final[int] = 5


class ToolTier(StrEnum):
    """工具风险分级：后续审批层按它决定执行前是否需要人工批准。"""

    READ_ONLY = "read_only"  # 只读工具：直接执行
    WRITE = "write"  # 有副作用：3.3 起执行前必须人工审批
    DANGEROUS = "dangerous"  # 高危操作：3.3 起执行前必须人工审批


class ToolStatus(StrEnum):
    """一次工具执行的三种结果状态，决定回传给模型的提示语。"""

    OK = "ok"  # 成功数据
    BUSINESS_ERROR = "business_error"  # 可预期的业务错误：消息写给模型看，可改参数重试
    SYSTEM_ERROR = "system_error"  # 系统异常或超时：只给脱敏提示，细节进日志


class ToolBusinessError(Exception):
    """工具内的业务错误。

    规则：
        消息会原样回传模型，必须可公开、不泄露内部实现，并尽量说明如何修正参数。
    """


F = TypeVar("F", bound=Callable[..., Awaitable[Any]])


@dataclass(frozen=True, slots=True)
class ToolContext:
    """工具执行上下文：身份由服务端注入，模型无法通过工具参数伪造。

    Attributes:
        owner_id: 当前登录用户 ID；kb_search 用它做权限过滤，todo_create 据此归属待办。
        request_id: 关联的请求 ID；离线脚本或测试没有请求时为 None。
    """

    owner_id: str
    request_id: str | None = None

    def __post_init__(self) -> None:
        """校验 owner_id 非空白。

        返回：
            无。

        异常：
            ValueError: owner_id 去掉空白后为空时抛出，避免把“没有身份”的调用放进来。

        作用：
            让权限过滤/归属字段在任何工具执行前就非空。
        """

        if not self.owner_id.strip():
            raise ValueError("owner_id 不能为空")


@dataclass(frozen=True, slots=True)
class ToolResult:
    """一次工具调用的归一化结果。

    Attributes:
        call_id: 模型给这次调用分配的 ID，回填到 tool 消息的 tool_call_id。
        tool_name: 被调用的工具名。
        status: 成功 / 业务错误 / 系统错误。
        content: 回传模型的 JSON 文本（单个 JSON 对象）。
        duration_ms: 从开始执行到产出结果的毫秒数。
    """

    call_id: str
    tool_name: str
    status: ToolStatus
    content: str
    duration_ms: int

    def to_tool_message(self) -> ChatCompletionToolMessageParam:
        """把结果转成 OpenAI 消息格式的 tool 消息。

        参数：
            无。

        返回：
            {"role": "tool", "tool_call_id": ..., "content": ...}。

        异常：
            无。

        作用：
            让调用方可以直接把结果追加进 messages 再请求模型。
        """

        return {"role": "tool", "tool_call_id": self.call_id, "content": self.content}


ToolHandler = Callable[[Any, ToolContext], Awaitable[dict[str, Any]]]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """一个已注册工具的全部元数据与处理器。

    Attributes:
        name: 工具名（唯一，发给模型）。
        description: 给模型看的用途说明，就是工具的“API 文档”。
        tier: 风险分级，决定后续是否需要审批。
        timeout_s: 单次执行超时（秒）。
        args_model: 参数 Pydantic 模型，用于生成 schema 与二次校验。
        parameters: 由 args_model 生成的 JSON Schema（发给模型）。
        handler: async 处理器，签名固定为 (args, ctx)。
    """

    name: str
    description: str
    tier: ToolTier
    timeout_s: float
    args_model: type[BaseModel]
    parameters: dict[str, Any]
    handler: ToolHandler


class ToolRegistry:
    """工具注册表：登记、导出 schema、执行模型发起的工具调用。"""

    def __init__(self) -> None:
        """创建空注册表。

        参数：
            无。

        返回：
            无（构造函数）。

        异常：
            无。

        作用：
            每个进程/会话持有一个实例；工具按注册顺序导出，便于稳定对比 prompt。
        """

        self._specs: dict[str, ToolSpec] = {}

    def tool(
        self,
        *,
        name: str,
        description: str,
        tier: ToolTier,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> Callable[[F], F]:
        """返回装饰器：把 async 函数登记为工具，并从签名自动推导参数模型与 schema。

        参数：
            name: 工具名，必须匹配 ^[a-z][a-z0-9_]{0,63}$ 且不能重复。
            description: 给模型看的用途说明，1–500 字符，不能为空白。
            tier: 风险分级。
            timeout_s: 单次执行超时（秒），必须大于 0。

        返回：
            装饰器函数：接收处理器并原样返回它，注册信息存进注册表。

        异常：
            ValueError: 名称/描述/超时非法，或同名工具已注册。
            TypeError: 处理器不是 async 函数、不是恰好 (args, ctx) 两个参数，
                或参数注解不是 (BaseModel 子类, ToolContext)。

        作用：
            注册在 import/启动阶段完成；签名或重名错误立即失败，避免运行到一半才发现。
        """

        if not _TOOL_NAME_RE.match(name):
            raise ValueError(f"工具名不合法：{name!r}，需小写字母开头且只含小写字母/数字/下划线")
        cleaned_description = description.strip()
        if not cleaned_description:
            raise ValueError(f"工具 {name} 的描述不能为空")
        if len(cleaned_description) > _MAX_DESCRIPTION_CHARS:
            raise ValueError(f"工具 {name} 的描述不能超过 {_MAX_DESCRIPTION_CHARS} 字符")
        if timeout_s <= 0:
            raise ValueError(f"工具 {name} 的 timeout_s 必须大于 0")

        def decorator(func: F) -> F:
            """登记处理器并返回它本身；执行时机：@registry.tool(...) 应用到函数时。

            参数：
                func: 被装饰的 async 处理器。

            返回：
                原函数，保持可调用与可测试。

            异常：
                ValueError: 同名工具已注册。
                TypeError: 处理器签名不符合约定。

            作用：
                从第一个参数注解取 Pydantic 模型生成 schema，再登记 ToolSpec。
            """

            if name in self._specs:
                raise ValueError(f"工具已注册：{name}")
            args_model = _extract_args_model(func)
            self._specs[name] = ToolSpec(
                name=name,
                description=cleaned_description,
                tier=tier,
                timeout_s=timeout_s,
                args_model=args_model,
                parameters=_build_parameters_schema(args_model),
                handler=cast("ToolHandler", func),
            )
            return func

        return decorator

    def tool_names(self) -> tuple[str, ...]:
        """返回已注册工具名（按注册顺序）。

        参数：
            无。

        返回：
            工具名元组；空注册表返回空元组。

        异常：
            无。

        作用：
            日志与未知工具错误消息里展示可用工具。
        """

        return tuple(self._specs)

    def get_spec(self, name: str) -> ToolSpec:
        """按名称取工具元数据。

        参数：
            name: 工具名。

        返回：
            ToolSpec。

        异常：
            KeyError: 工具未注册时抛出。

        作用：
            供测试与后续审批层读取 tier / timeout 等元数据。
        """

        spec = self._specs.get(name)
        if spec is None:
            raise KeyError(name)
        return spec

    def openai_tools(self) -> list[dict[str, Any]]:
        """导出为 OpenAI/DeepSeek function calling 的 tools 参数。

        参数：
            无。

        返回：
            [{"type": "function", "function": {"name", "description", "parameters"}}] 列表；
            空注册表返回空列表。

        异常：
            无。

        作用：
            直接作为 DeepSeekClient.chat(tools=...) 的入参，每次请求复用同一结构。
        """

        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._specs.values()
        ]

    async def execute(self, call: ToolCall, *, context: ToolContext) -> ToolResult:
        """执行一次工具调用，并把任何失败归一成回传模型的结果。

        参数：
            call: 模型发起的一次工具调用（id / name / arguments_json）。
            context: 执行上下文，owner_id 由服务端填入，不接受模型参数。

        返回：
            ToolResult；任何异常都会被捕获并转成 BUSINESS_ERROR 或 SYSTEM_ERROR，
            不会向外抛出（CancelledError 除外，取消必须向上传播）。

        异常：
            ValueError: context 的 owner_id 为空（由 ToolContext 构造时抛出）。

        作用：
            开 tool.call span，记录 tool.name / tool.success / tool.duration_ms 供 Langfuse 查看。
        """

        started = time.perf_counter()
        with _tracer.start_as_current_span("tool.call") as span:
            span.set_attribute("tool.name", call.name)
            result = await self._execute_inner(call, context, started)
            span.set_attribute("tool.success", result.status is ToolStatus.OK)
            span.set_attribute("tool.duration_ms", result.duration_ms)
            return result

    async def _execute_inner(
        self,
        call: ToolCall,
        context: ToolContext,
        started: float,
    ) -> ToolResult:
        """execute 的主体：查表 → 解析参数 → 二次校验 → 超时执行 → 归一结果。

        参数：
            call: 工具调用。
            context: 执行上下文。
            started: 开始时刻（time.perf_counter 读数），用于计算耗时。

        返回：
            ToolResult（成功 / 业务错误 / 系统错误三种之一）。

        异常：
            无；业务错误与系统异常都转成错误结果，取消异常向上传播。

        作用：
            把“模型参数不可信”和“工具实现不可信”都挡在回传消息之外。
        """

        spec = self._specs.get(call.name)
        if spec is None:
            available = "、".join(self._specs) or "无"
            logger.warning("tool_call_unknown", tool_name=call.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.BUSINESS_ERROR,
                f"未知工具：{call.name}；可用工具：{available}",
                hint="请从可用工具中选择，或直接回答用户。",
                started=started,
            )

        try:
            raw_args = json.loads(call.arguments_json or "{}")
        except json.JSONDecodeError as exc:
            logger.info("tool_call_invalid_json", tool_name=spec.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.BUSINESS_ERROR,
                f"参数不是合法 JSON：{exc.msg}",
                hint="请输出符合参数 schema 的 JSON 对象。",
                started=started,
            )
        if not isinstance(raw_args, dict):
            logger.info("tool_call_non_object", tool_name=spec.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.BUSINESS_ERROR,
                "参数必须是 JSON 对象",
                hint="请按参数 schema 传入一个 JSON 对象。",
                started=started,
            )

        try:
            args = spec.args_model.model_validate(raw_args)
        except ValidationError as exc:
            problems = "；".join(
                f"{'.'.join(str(part) for part in error['loc']) or '参数'}: {error['msg']}"
                for error in exc.errors()[:_MAX_VALIDATION_ERRORS]
            )
            logger.info(
                "tool_call_invalid_arguments",
                tool_name=spec.name,
                call_id=call.id,
                error_count=len(exc.errors()),
            )
            return self._error_result(
                call,
                ToolStatus.BUSINESS_ERROR,
                f"参数校验失败：{problems}",
                hint="请按参数 schema 修正后重试，不要重复同样的参数。",
                started=started,
            )

        try:
            data = await asyncio.wait_for(spec.handler(args, context), timeout=spec.timeout_s)
        except TimeoutError:
            logger.warning(
                "tool_call_timeout",
                tool_name=spec.name,
                call_id=call.id,
                timeout_s=spec.timeout_s,
            )
            return self._error_result(
                call,
                ToolStatus.SYSTEM_ERROR,
                f"工具执行超时（{spec.timeout_s:g} 秒）",
                hint="可以缩小查询范围或稍后重试。",
                started=started,
            )
        except ToolBusinessError as exc:
            logger.info("tool_call_business_error", tool_name=spec.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.BUSINESS_ERROR,
                str(exc) or "工具无法完成该请求",
                hint="请根据错误信息调整参数；无法调整时向用户说明原因。",
                started=started,
            )
        except Exception:
            # 系统异常不能把内部细节回传模型：消息统一脱敏，堆栈只进日志
            logger.exception("tool_call_failed", tool_name=spec.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.SYSTEM_ERROR,
                "工具暂时不可用",
                hint="请稍后重试，或改用其他方式回答用户。",
                started=started,
            )

        try:
            content = json.dumps({"ok": True, "data": data}, ensure_ascii=False)
        except (TypeError, ValueError):
            logger.exception("tool_call_unserializable", tool_name=spec.name, call_id=call.id)
            return self._error_result(
                call,
                ToolStatus.SYSTEM_ERROR,
                "工具返回了无法序列化的结果",
                hint="请稍后重试或联系管理员。",
                started=started,
            )

        duration_ms = _elapsed_ms(started)
        logger.info(
            "tool_call_finished",
            tool_name=spec.name,
            call_id=call.id,
            status=ToolStatus.OK.value,
            duration_ms=duration_ms,
        )
        return ToolResult(
            call_id=call.id,
            tool_name=spec.name,
            status=ToolStatus.OK,
            content=content,
            duration_ms=duration_ms,
        )

    async def execute_calls(
        self,
        calls: Sequence[ToolCall],
        *,
        context: ToolContext,
        max_calls: int = MAX_CALLS_PER_TURN,
    ) -> list[ToolResult]:
        """执行模型一次回复里的全部工具调用，并强制单轮最大调用次数。

        参数：
            calls: 模型本次回复里的工具调用，按出现顺序执行。
            context: 执行上下文。
            max_calls: 单轮最多实际执行的调用数，默认 MAX_CALLS_PER_TURN（4），必须 >= 1。

        返回：
            与 calls 等长、同序的 ToolResult 列表；第 max_calls 个之后的调用不执行，
            结果是对应调用 ID 的 BUSINESS_ERROR，提示模型减少调用。

        异常：
            ValueError: max_calls < 1 时抛出，属于调用方配置错误。

        作用：
            只限额执行，不吞掉“超限”这个事实：每个超限 call_id 都有对应 tool 消息可回传模型。
        """

        if max_calls < 1:
            raise ValueError("max_calls 必须大于等于 1")
        results: list[ToolResult] = []
        for index, call in enumerate(calls):
            if index < max_calls:
                results.append(await self.execute(call, context=context))
                continue
            started = time.perf_counter()
            logger.warning(
                "tool_call_over_limit",
                tool_name=call.name,
                call_id=call.id,
                max_calls=max_calls,
            )
            results.append(
                self._error_result(
                    call,
                    ToolStatus.BUSINESS_ERROR,
                    f"超过单轮最大工具调用数（{max_calls} 个），本次调用未执行",
                    hint="请只保留最必要的调用，合并重复查询后再试。",
                    started=started,
                )
            )
        return results

    def _error_result(
        self,
        call: ToolCall,
        status: ToolStatus,
        message: str,
        *,
        hint: str,
        started: float,
    ) -> ToolResult:
        """构造错误状态的结果。

        参数：
            call: 原始工具调用（保留 call_id 与 tool_name）。
            status: BUSINESS_ERROR 或 SYSTEM_ERROR。
            message: 给模型看的错误说明，不能含内部细节。
            hint: 给模型的下一步建议。
            started: 开始时刻，用于计算耗时。

        返回：
            ToolResult，content 为错误 JSON 文本。

        异常：
            无。

        作用：
            统一错误结果的 JSON 结构，让模型和日志都能稳定解析。
        """

        duration_ms = _elapsed_ms(started)
        content = json.dumps(
            {
                "ok": False,
                "error_type": status.value,
                "message": message,
                "hint": hint,
            },
            ensure_ascii=False,
        )
        return ToolResult(
            call_id=call.id,
            tool_name=call.name,
            status=status,
            content=content,
            duration_ms=duration_ms,
        )


def _extract_args_model(func: Callable[..., Any]) -> type[BaseModel]:
    """从处理器签名里推导参数 Pydantic 模型与上下文注解是否符合约定。

    参数：
        func: 被装饰的工具处理器，必须是 async 函数，签名 (args, ctx)。

    返回：
        第一个参数注解对应的 BaseModel 子类。

    异常：
        TypeError: 不是 async 函数、参数个数不是 2、第一个参数不是 BaseModel 子类、
            第二个参数不是 ToolContext，或类型注解无法解析时抛出。

    作用：
        装饰器据此自动生成 schema，并保证所有工具都从上下文拿身份而不是参数。
    """

    if not inspect.iscoroutinefunction(func):
        raise TypeError("工具处理器必须是 async 函数")
    parameters = list(inspect.signature(func).parameters.values())
    if len(parameters) != 2:
        raise TypeError("工具处理器必须恰好有两个参数 (args, ctx)")
    try:
        hints = get_type_hints(func)
    except Exception as exc:
        raise TypeError("工具处理器的类型注解无法解析") from exc
    args_model = hints.get(parameters[0].name)
    if not (isinstance(args_model, type) and issubclass(args_model, BaseModel)):
        raise TypeError("工具处理器的第一个参数必须标注为 BaseModel 子类")
    if hints.get(parameters[1].name) is not ToolContext:
        raise TypeError("工具处理器的第二个参数必须标注为 ToolContext")
    return args_model


def _build_parameters_schema(model: type[BaseModel]) -> dict[str, Any]:
    """把 Pydantic 参数模型转成 function calling 的 parameters JSON Schema。

    参数：
        model: 参数 BaseModel 子类。

    返回：
        {"type": "object", "properties": {...}, "required": [...], 可选 "$defs": {...}}。

    异常：
        无；schema 生成失败会以 pydantic 的异常在启动阶段直接暴露。

    作用：
        去掉顶层 title 等与模型无关的元数据，只保留模型选参数所需的字段定义。
    """

    raw = model.model_json_schema()
    schema: dict[str, Any] = {
        "type": "object",
        "properties": raw.get("properties", {}),
    }
    required = raw.get("required")
    if required:
        schema["required"] = required
    definitions = raw.get("$defs")
    if definitions:
        schema["$defs"] = definitions
    return schema


def _elapsed_ms(started: float) -> int:
    """计算从 started 到现在的毫秒数。

    参数：
        started: time.perf_counter() 的读数。

    返回：
        非负整数毫秒。

    异常：
        无。

    作用：
        统一耗时计算口径，供 ToolResult 与 tool.call span 使用。
    """

    return int((time.perf_counter() - started) * 1000)
