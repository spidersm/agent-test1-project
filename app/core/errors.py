"""统一错误模型与全局异常处理器。

职责：
    1) 定义错误码枚举 ErrorCode 与异常族 AppError；
    2) 定义对外的错误响应结构（error.code / message / request_id / retryable）；
    3) 注册全局处理器，把任意异常映射成同一种结构。

边界：
    不判断业务规则——"什么时候该抛哪个错"由业务代码决定；
    不负责 HTTP 状态码以外的协议细节。

依赖：
    FastAPI / Starlette 的异常类型、structlog logger。
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger

logger = get_logger(__name__)


class ErrorCode(StrEnum):
    """机器可读的错误码。

    规则：
        - 一旦发布，语义不再变更；新增只加不改；
        - 客户端按 code 分支，不解析 message。
    """

    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    UNAUTHENTICATED = "UNAUTHENTICATED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    RATE_LIMITED = "RATE_LIMITED"
    TOO_MANY_STREAMS = "TOO_MANY_STREAMS"
    SERVICE_DEGRADED = "SERVICE_DEGRADED"
    SERVER_BUSY = "SERVER_BUSY"
    QUEUE_FULL = "QUEUE_FULL"
    UPSTREAM_TIMEOUT = "UPSTREAM_TIMEOUT"
    UPSTREAM_RATE_LIMITED = "UPSTREAM_RATE_LIMITED"
    INTERNAL = "INTERNAL"


class AppError(Exception):
    """所有"可预期"错误的基类。

    设计规则：
        - 子类只用类属性声明 code / http_status / default_message / retryable；
        - 实例化时可以覆盖 message，但不能写入堆栈、SQL 原文、上游原始报文；
        - details 只放可公开的结构化信息（字段名、限制值、失败的检查项）。

    Attributes:
        code: 机器可读错误码。
        http_status: 返回给客户端的 HTTP 状态码。
        default_message: 默认面向用户的提示文案。
        retryable: 客户端是否可以原样重试。
        message: 本次实例的实际文案（默认等于 default_message）。
        details: 可选的补充信息，可为 None。
        retry_after: 建议等待秒数，仅 429 / 503 使用，可为 None。
    """

    code: ErrorCode = ErrorCode.INTERNAL
    http_status: int = 500
    default_message: str = "服务内部错误"
    retryable: bool = False

    def __init__(
        self,
        message: str | None = None,
        *,
        details: Any = None,
        retry_after: int | None = None,
    ) -> None:
        """构造一个错误实例。

        参数：
            message: 覆盖默认文案；不传则用 default_message。面向用户，禁止放内部细节。
            details: 结构化补充信息，序列化后直接进响应体；必须可 JSON 序列化。
            retry_after: 建议重试等待秒数，必须为正整数；仅对可重试错误有意义。

        返回：
            无（构造函数）。

        异常：
            ValueError: retry_after 传入 <= 0 时抛出，避免客户端拿到无意义的等待时间。
        """

        if retry_after is not None and retry_after <= 0:
            raise ValueError("retry_after 必须为正整数秒")

        super().__init__(message or self.default_message)
        self.message = message or self.default_message
        self.details = details
        self.retry_after = retry_after

    def to_payload(self, request_id: str) -> dict[str, Any]:
        """把异常转成响应体中的 error 字段。

        参数：
            request_id: 当前请求 ID，来自日志上下文。

        返回：
            形如 {"code": "...", "message": "...", "request_id": "...", "retryable": false}
            的字典；details 与 retry_after 为 None 时不出现，保持响应体精简。

        副作用：
            无，纯数据转换。
        """

        payload: dict[str, Any] = {
            "code": self.code.value,
            "message": self.message,
            "request_id": request_id,
            "retryable": self.retryable,
        }
        if self.details is not None:
            payload["details"] = self.details
        if self.retry_after is not None:
            payload["retry_after"] = self.retry_after
        return payload


class InvalidArgumentError(AppError):
    """请求参数不合法（400）。"""

    code = ErrorCode.INVALID_ARGUMENT
    http_status = 400
    default_message = "请求参数不合法"


class UnauthenticatedError(AppError):
    """未认证或登录已过期（401）。"""

    code = ErrorCode.UNAUTHENTICATED
    http_status = 401
    default_message = "未认证或登录已过期"


class ForbiddenError(AppError):
    """无权访问该资源（403）。"""

    code = ErrorCode.FORBIDDEN
    http_status = 403
    default_message = "无权访问该资源"


class NotFoundError(AppError):
    """资源不存在（404）。"""

    code = ErrorCode.NOT_FOUND
    http_status = 404
    default_message = "资源不存在"


class ConflictError(AppError):
    """资源状态冲突（409）。"""

    code = ErrorCode.CONFLICT
    http_status = 409
    default_message = "资源已被修改，请刷新后重试"


class InsufficientBalanceError(AppError):
    """上游账户余额不足（402）。

    注意：这是"我们调用上游"时的失败，不是用户欠费；对客户端体现为服务不可用。
    """

    code = ErrorCode.INSUFFICIENT_BALANCE
    http_status = 402
    default_message = "服务额度不足"


class RateLimitedError(AppError):
    """请求频率超限（429），可重试。"""

    code = ErrorCode.RATE_LIMITED
    http_status = 429
    default_message = "请求过于频繁，请稍后再试"
    retryable = True


class TooManyStreamsError(AppError):
    """同一用户并发流式连接超限（429），可重试。"""

    code = ErrorCode.TOO_MANY_STREAMS
    http_status = 429
    default_message = "同时进行的对话过多，请关闭部分页面后重试"
    retryable = True


class ServiceDegradedError(AppError):
    """服务降级 / 依赖未就绪（503），可重试。"""

    code = ErrorCode.SERVICE_DEGRADED
    http_status = 503
    default_message = "服务暂时不可用，请稍后重试"
    retryable = True


class ServerBusyError(AppError):
    """服务过载，背压拒绝（503），可重试。"""

    code = ErrorCode.SERVER_BUSY
    http_status = 503
    default_message = "服务繁忙，请稍后重试"
    retryable = True


class QueueFullError(AppError):
    """异步队列已满（503），可重试。"""

    code = ErrorCode.QUEUE_FULL
    http_status = 503
    default_message = "任务队列已满，请稍后重试"
    retryable = True


class UpstreamTimeoutError(AppError):
    """调用上游超时（504），可重试。"""

    code = ErrorCode.UPSTREAM_TIMEOUT
    http_status = 504
    default_message = "上游服务响应超时，请稍后重试"
    retryable = True


class UpstreamRateLimitedError(AppError):
    """上游限流（503），可重试。"""

    code = ErrorCode.UPSTREAM_RATE_LIMITED
    http_status = 503
    default_message = "上游服务繁忙，请稍后重试"
    retryable = True


class InternalError(AppError):
    """未知错误（500），不可重试，对外只给通用文案。"""

    code = ErrorCode.INTERNAL
    http_status = 500
    default_message = "服务内部错误"


class ErrorDetail(BaseModel):
    """错误响应中 error 字段的结构，仅用于 OpenAPI 文档展示。"""

    code: str = Field(description="机器可读错误码")
    message: str = Field(description="面向用户的提示，不含内部细节")
    request_id: str = Field(description="请求 ID，报障时提供")
    retryable: bool = Field(description="客户端是否可以原样重试")
    retry_after: int | None = Field(default=None, description="建议等待秒数")
    details: Any | None = Field(default=None, description="结构化补充信息")


class ErrorResponse(BaseModel):
    """统一错误响应体：所有 4xx / 5xx 都是这个形状。"""

    error: ErrorDetail


# HTTP 状态码到错误码的兜底映射：用于框架层直接抛 HTTPException 的场景
# （例如访问了不存在的路由，Starlette 会抛 404）
_STATUS_TO_CODE: dict[int, ErrorCode] = {
    400: ErrorCode.INVALID_ARGUMENT,
    401: ErrorCode.UNAUTHENTICATED,
    402: ErrorCode.INSUFFICIENT_BALANCE,
    403: ErrorCode.FORBIDDEN,
    404: ErrorCode.NOT_FOUND,
    405: ErrorCode.INVALID_ARGUMENT,
    409: ErrorCode.CONFLICT,
    429: ErrorCode.RATE_LIMITED,
    503: ErrorCode.SERVICE_DEGRADED,
}


def _request_id_of(request: Request) -> str:
    """读取本次请求的 request_id。

    参数：
        request: 当前请求对象。

    返回：
        request_id 字符串；取不到时返回 "-"。

    为什么从 request.state 取而不是从日志上下文取：
        500 响应由最外层的 ServerErrorMiddleware 处理，那时 RequestIDMiddleware
        已经退出、contextvars 已清理；而 request.state 挂在 ASGI scope 上，
        能活到异常处理器执行完。
    """

    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else "-"


def register_exception_handlers(app: FastAPI) -> None:
    """注册全局异常处理器。

    参数：
        app: FastAPI 实例，通常在 create_app() 中传入。

    返回：
        无。

    副作用：
        修改 app 的异常处理器表；重复注册会覆盖同名处理器。

    规则：
        处理器按"从具体到宽泛"注册：AppError -> 校验错误 -> HTTPException -> Exception，
        保证更具体的错误先被匹配。
    """

    # @app.exception_handler(AppError)：FastAPI 装饰器，把函数注册为 AppError 的处理器；
    # 执行时机：业务代码抛出 AppError 且未被捕获时，在请求上下文内调用
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: Exception) -> JSONResponse:
        """把 AppError 转成统一响应。

        参数：
            request: 当前请求，用于取路径与方法写日志。
            exc: 实际类型一定是 AppError；这里用 assert 收窄类型并防御注册错误。

        返回：
            JSONResponse，状态码取 exc.http_status；可重试错误附带 Retry-After 头。
        """

        # FastAPI 按类型匹配处理器，进入这里的必然是 AppError；
        # assert 让 mypy 知道具体类型，同时把"注册表被改错"变成启动后立即可见的错误
        assert isinstance(exc, AppError), "handle_app_error 只能处理 AppError"

        # 5xx 用 error 级别（要告警），4xx 用 warning 级别（只统计不告警）
        log_method = logger.error if exc.http_status >= 500 else logger.warning
        log_method(
            "app_error",
            code=exc.code.value,
            status=exc.http_status,
            method=request.method,
            path=request.url.path,
        )

        request_id = _request_id_of(request)
        headers: dict[str, str] = {"X-Request-ID": request_id}
        if exc.retry_after is not None:
            headers["Retry-After"] = str(exc.retry_after)

        return JSONResponse(
            status_code=exc.http_status,
            content={"error": exc.to_payload(request_id)},
            headers=headers,
        )

    # @app.exception_handler(RequestValidationError)：FastAPI 装饰器；
    # 执行时机：请求体 / 查询参数 / 路径参数不满足 Pydantic 模型时
    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
        """把参数校验错误转成 400 INVALID_ARGUMENT。

        参数：
            request: 当前请求。
            exc: 实际类型为 RequestValidationError。

        返回：
            400 响应；details 为字段级错误列表，前端可直接标红对应输入框。
        """

        assert isinstance(exc, RequestValidationError), "处理器注册错误"

        # 把 Pydantic 的 loc 元组拼成 "body.question" 这种前端可读的路径
        details = [
            {
                "field": ".".join(str(part) for part in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]

        logger.warning(
            "validation_error",
            method=request.method,
            path=request.url.path,
            field_count=len(details),
        )

        request_id = _request_id_of(request)
        error = InvalidArgumentError("请求参数不合法", details=details)
        return JSONResponse(
            status_code=400,
            content={"error": error.to_payload(request_id)},
            headers={"X-Request-ID": request_id},
        )

    # @app.exception_handler(StarletteHTTPException)：注册框架层 HTTP 异常的处理器；
    # 执行时机：路由不存在（404）、方法不允许（405）等框架直接抛异常的场景
    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
        """把框架层 HTTPException 转成统一结构。

        参数：
            request: 当前请求。
            exc: 实际类型为 StarletteHTTPException。

        返回：
            与原状态码一致的统一错误响应；404 统一文案为"资源不存在"。
        """

        assert isinstance(exc, StarletteHTTPException), "处理器注册错误"

        code = _STATUS_TO_CODE.get(exc.status_code, ErrorCode.INTERNAL)
        # 4xx 可以直接用框架给的 detail；5xx 一律用通用文案，避免泄露内部信息
        message = str(exc.detail) if exc.status_code < 500 else "服务内部错误"

        logger.warning(
            "http_exception",
            status=exc.status_code,
            method=request.method,
            path=request.url.path,
        )

        request_id = _request_id_of(request)
        payload = {
            "code": code.value,
            "message": message,
            "request_id": request_id,
            "retryable": False,
        }
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": payload},
            headers={"X-Request-ID": request_id},
        )

    # @app.exception_handler(Exception)：兜底处理器；
    # 执行时机：任何没被上面三个处理器接住的异常，最后都会到这里
    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """兜底处理未知异常。

        参数：
            request: 当前请求。
            exc: 任意未预期异常。

        返回：
            500 响应，body 只有通用文案；堆栈、异常消息只写日志。

        规则：
            这里绝不能把 str(exc) 放进响应体——它可能包含 SQL、文件路径、密钥。
        """

        # 先取 ID：响应体、响应头、日志三处必须用同一个值
        request_id = _request_id_of(request)

        # 这里必须显式传 request_id：本处理器由最外层 ServerErrorMiddleware 调用，
        # 那时 RequestIDMiddleware 的 finally 已经执行过 clear_request_context()，
        # merge_contextvars 取不到值——而这条 error 日志恰恰是最需要请求 ID 的一条
        logger.exception(
            "unhandled_exception",
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            exc_type=type(exc).__name__,
        )

        error = InternalError()
        return JSONResponse(
            status_code=500,
            content={"error": error.to_payload(request_id)},
            headers={"X-Request-ID": request_id},
        )
