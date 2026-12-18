# 文件：app/api/routes/usage.py
"""用量查询路由。

职责：
    返回当前登录用户当天的 token 与人民币成本汇总。

边界：
    不做单条明细查询；不做跨用户查询；不做报表/图表。

依赖：
    FastAPI、app.api.deps、app.llm.usage_store、app.schemas.usage。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user, get_usage_store
from app.llm.usage_store import UsageStore
from app.schemas.usage import UsageMeOut

router = APIRouter(prefix="/v1/usage", tags=["usage"])


# @router.get：注册 GET /v1/usage/me；依赖 get_current_user，未认证不会执行本函数
@router.get("/me", response_model=UsageMeOut, summary="查询本人当日用量")
async def read_my_usage(
    user_id: Annotated[str, Depends(get_current_user)],
    usage_store: Annotated[UsageStore, Depends(get_usage_store)],
) -> UsageMeOut:
    """查询当前登录用户当天的 token 与费用。

    参数：
        user_id: JWT sub；只查询这个用户，不接受客户端传入的 user 参数。
        usage_store: 应用级用量仓库。

    返回：
        UsageMeOut；没有记录时所有计数为 0、成本为 0.000000。

    异常：
        ServiceDegraded: 用量仓库未初始化时由依赖抛出。

    副作用：
        只读一次数据库；不写日志。
    """

    today = datetime.now(UTC).date()
    summary = await usage_store.daily_summary(user_id, day=today)

    return UsageMeOut(
        day=today,
        requests=summary.requests,
        prompt_tokens=summary.prompt_tokens,
        completion_tokens=summary.completion_tokens,
        cache_hit_tokens=summary.cache_hit_tokens,
        total_tokens=summary.total_tokens,
        cost_cny=str(summary.cost_cny),
    )
