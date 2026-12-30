"""结构化日志管道。

职责：
    初始化一次全局日志配置，把应用日志、uvicorn 日志、httpx 日志统一写成
    "一行一条 JSON"到 stdout；并提供 request_id 的上下文绑定与读取。

边界：
    不做日志采集、不落盘、不做字段脱敏。调用方必须保证不把密钥、完整 SQL、
    用户隐私写进日志字段。

依赖：
    structlog、标准库 logging；只读取 Settings.log_level。
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Final

import structlog
from opentelemetry import trace as otel_trace

from app.core.config import Settings

# 这些 logger 由第三方库自带 handler，不清掉会把同一行日志打印两遍
_THIRD_PARTY_LOGGERS: Final[tuple[str, ...]] = (
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "httpx",
)

# 给本模块挂上去的 handler 打个标记，重复初始化时只移除自己挂的那个，
# 避免误删 pytest、gunicorn 等外部环境挂上的 handler
_HANDLER_MARKER: Final[str] = "_agent_lab_json_handler"


def add_trace_context(
    logger: Any,
    method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """把当前 span 的 trace_id / span_id 注入日志事件。

    参数：
        logger: structlog 传入的 logger 对象；本函数不使用。
        method_name: 日志方法名（info / warning ...）；本函数不使用。
        event_dict: 本次日志的事件字典，会被原地补充字段。

    返回：
        补充了 trace_id / span_id 的事件字典；没有活动 span 时原样返回。

    规则：
        - trace_id 是 32 位十六进制，与 Langfuse 里看到的完全一致；
        - 只在 span 有效时添加，避免写入全 0 的假 ID。

    副作用：无，纯字典处理。
    """

    span_context = otel_trace.get_current_span().get_span_context()
    if span_context.is_valid:
        event_dict["trace_id"] = format(span_context.trace_id, "032x")
        event_dict["span_id"] = format(span_context.span_id, "016x")
    return event_dict


def configure_logging(settings: Settings) -> None:
    """配置全局日志管道（structlog + 标准库 logging）。

    参数：
        settings: 应用配置对象；本函数只使用 settings.log_level
                  （DEBUG / INFO / WARNING / ERROR 之一）。

    返回：
        无。

    副作用：
        1. 向 root logger 挂一个 JSON formatter 的 StreamHandler；
        2. 清空 uvicorn / httpx 自带 handler，并让它们冒泡到 root；
        3. 修改 structlog 的全局配置（进程级，影响所有 logger）。

    规则：
        - 必须在应用启动时调用一次；重复调用是安全的；
        - 不做任何网络或磁盘 IO，纯内存操作。
    """

    # 公共 processor：structlog 记录与标准库记录都要经过这一段，
    # 保证两类日志的字段完全一致
    shared_processors: list[Any] = [
        # 把 contextvars 里的 request_id 合并进事件字典（并发安全：每个协程独立）
        structlog.contextvars.merge_contextvars,
        # 把当前 span 的 trace_id / span_id 注入事件字典，挂载 trace_id processor
        add_trace_context,
        # 注入 logger 名（模块名），例如 app.api.routes.health
        structlog.stdlib.add_logger_name,
        # 注入小写级别字段：info / warning / error
        structlog.stdlib.add_log_level,
        # 注入 ISO8601 UTC 时间戳，跨时区排查不用换算
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        # 支持 logger.info(..., stack_info=True) 时附加调用栈
        structlog.processors.StackInfoRenderer(),
    ]

    # structlog 自己的处理链：最后一步把事件字典交给 ProcessorFormatter 渲染
    structlog.configure(
        processors=[*shared_processors, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        # 后端用标准库 logger，才能与 uvicorn 共用同一个 formatter
        logger_factory=structlog.stdlib.LoggerFactory(),
        # 返回 BoundLogger：支持 logger.info("事件名", key=value) 的调用方式
        wrapper_class=structlog.stdlib.BoundLogger,
        # 首次使用时缓存 logger 对象，减少每条日志的构造开销
        cache_logger_on_first_use=True,
    )

    # 真正负责把事件字典渲染成一行 JSON 的 formatter
    formatter = structlog.stdlib.ProcessorFormatter(
        # 非 structlog 来源的记录（uvicorn / httpx）先补上公共字段
        foreign_pre_chain=shared_processors,
        processors=[
            # 去掉 ProcessorFormatter 内部添加的元数据，避免脏字段进日志
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            # 把异常转成字符串；没有异常时原样透传
            structlog.processors.format_exc_info,
            # 输出 JSON；ensure_ascii=False 让中文按 UTF-8 原样输出，方便人读
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    # 打标记：下次重复调用时能识别出"这是我挂的 handler"
    setattr(handler, _HANDLER_MARKER, True)

    root_logger = logging.getLogger()
    # 只移除本模块上次挂的 handler，保留外部环境（pytest 等）挂的 handler
    for existing in list(root_logger.handlers):
        if getattr(existing, _HANDLER_MARKER, False):
            root_logger.removeHandler(existing)
    root_logger.addHandler(handler)
    root_logger.setLevel(settings.log_level)

    for name in _THIRD_PARTY_LOGGERS:
        third_party_logger = logging.getLogger(name)
        # 清掉第三方自带的输出，否则同一行会打印两次
        third_party_logger.handlers.clear()
        # propagate=True：交给 root，从而走同一个 JSON formatter
        third_party_logger.propagate = True


def get_logger(name: str) -> Any:
    """取得结构化 logger。

    参数：
        name: 通常传模块的 __name__，会作为日志的 logger 字段输出。

    返回：
        支持 .debug / .info / .warning / .error / .exception 的 BoundLogger；
        是否真正输出由 configure_logging 设置的级别决定。

    副作用：
        无；logger 对象是代理，不会因为多次调用而产生额外连接或线程。
    """

    return structlog.stdlib.get_logger(name)


def bind_request_context(request_id: str) -> None:
    """把 request_id 绑定到当前协程上下文。

    参数：
        request_id: 已校验或新生成的请求 ID；长度 8–64，只含字母、数字、下划线、短横线。

    返回：
        无。

    副作用：
        绑定是"协程局部"的：同一次请求内所有日志自动带该字段，
        不会串到并发处理的其他请求上。
    """

    structlog.contextvars.bind_contextvars(request_id=request_id)


def clear_request_context() -> None:
    """清空当前协程的日志上下文。

    必须在请求结束时调用，且要放在 finally 里：否则上下文会泄漏到复用该协程的
    下一个请求，出现"别人的 request_id 出现在我的日志里"。

    返回：
        无。
    """

    structlog.contextvars.clear_contextvars()
