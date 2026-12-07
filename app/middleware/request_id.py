"""请求 ID 中间件（纯 ASGI 实现）。

职责：
    为每个 HTTP 请求确定一个 request_id，绑定到日志上下文，并写回响应头。

边界：
    不生成业务 ID、不做鉴权、不记录访问日志（访问日志由 uvicorn 负责）。

依赖：
    Starlette 的 Headers；项目内的日志上下文函数。
"""

from __future__ import annotations

import re
import uuid
from typing import Final, cast

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import bind_request_context, clear_request_context

# 响应头与请求头使用同一个字段名；HTTP 头大小写不敏感，统一按小写读取
REQUEST_ID_HEADER: Final[str] = "X-Request-ID"

# 合法 ID 的规则：8–64 位，只允许字母、数字、下划线、短横线。
# 限制字符集是为了防止有人往 header 里塞换行符做日志注入
_REQUEST_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _new_request_id() -> str:
    """生成一个新的请求 ID。

    返回：
        形如 "req_9f2c1a7b3d4e5f60" 的字符串：前缀便于检索，16 位十六进制保证低冲突。

    副作用：
        无；不依赖随机种子，进程重启也不影响唯一性。
    """

    return f"req_{uuid.uuid4().hex[:16]}"


class RequestIDMiddleware:
    """为每个 HTTP 请求准备 request_id 的纯 ASGI 中间件。

    为什么不用 BaseHTTPMiddleware：
        后者会把请求包进额外任务，对流式响应与取消传播有已知影响；
        后续 SSE 是核心能力，所以这里直接操作 ASGI 三件套。
    """

    def __init__(self, app: ASGIApp) -> None:
        """保存下游应用。

        参数：
            app: 下游 ASGI 应用（FastAPI 实例）。

        返回：
            无。
        """

        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """处理一次 ASGI 调用。

        参数：
            scope: 连接元信息，HTTP 请求里包含 headers。
            receive: 接收请求体的协程。
            send: 发送响应的协程。

        返回：
            无。

        规则：
            - 非 HTTP 连接（如 websocket）直接透传，不加 ID；
            - 请求结束（含异常）必须在 finally 里清理上下文。
        """

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        incoming = headers.get(REQUEST_ID_HEADER.lower())

        # 客户端传的 ID 必须先校验：非法值一律丢弃并重新生成，防止日志注入
        if incoming is not None and _REQUEST_ID_PATTERN.fullmatch(incoming) is not None:
            request_id = incoming
        else:
            request_id = _new_request_id()

        bind_request_context(request_id)

        # 同时把 request_id 放进 ASGI scope 的 state：
        # 500 响应由最外层 ServerErrorMiddleware 处理，那时本中间件已退出、
        # contextvars 已清理，异常处理器只能从 request.state 里拿到这个值
        scope_state = scope.setdefault("state", {})
        scope_state["request_id"] = request_id

        async def send_with_header(message: Message) -> None:
            """在响应起始消息上补 X-Request-ID 头。

            参数：
                message: ASGI 响应消息，可能是 http.response.start 或 http.response.body。

            返回：
                无。

            规则：
                只在 http.response.start 上处理；如果异常处理器已经写过头，
                这里就跳过，避免同一个头出现两次。
            """

            if message["type"] == "http.response.start":
                # ASGI 的 headers 是 list[tuple[bytes, bytes]]，
                # 这里用 cast 告诉类型检查器具体形状（运行时本来就是）
                raw_headers = cast("list[tuple[bytes, bytes]]", message["headers"])
                header_name = REQUEST_ID_HEADER.lower().encode("ascii")
                already_present = any(name.lower() == header_name for name, _ in raw_headers)
                if not already_present:
                    raw_headers.append((header_name, request_id.encode("ascii")))

            await send(message)

        try:
            await self.app(scope, receive, send_with_header)
        finally:
            # 无论正常结束、抛异常还是客户端断开，都必须清理，避免污染下一个请求
            clear_request_context()
