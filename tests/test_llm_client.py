# 文件：tests/test_llm_client.py
"""DeepSeek 客户端的单元测试（注入假请求，不打真实网络，也不依赖 HTTP 库版本）。

覆盖五件事：
1. 429 后按退避重试并成功；
2. 401 后自动切换 standby Key；
3. 400 不重试，直接抛 InvalidArgumentError；
4. 读超时重试耗尽后抛 UpstreamTimeoutError；
5. usage 与成本被正确提取。

为什么不 mock HTTP：
    SDK 内部使用的 HTTP 库可能与项目里的 httpx 不是同一个包/版本，
    respx 这类基于 httpx 的拦截器会失效，测试就退化成打真实网络。
    所以在 _request 这一层注入假实现，测试只验证重试、换 Key、计费逻辑。
"""

from __future__ import annotations

from typing import Any

import pytest
from openai.types.chat import ChatCompletion

from app.core.config import Settings
from app.core.errors import InvalidArgumentError, UpstreamTimeoutError
from app.llm.client import DeepSeekClient, FailureKind, UpstreamFailureError
from app.llm.keyring import ApiKey, KeyPurpose


def _settings(**overrides: Any) -> Settings:
    """构造 test 环境配置。

    参数：
        overrides: 覆盖字段；默认给 dev 与 standby 两把 Key、重试 1 次。

    返回：
        Settings 实例。
    """

    defaults: dict[str, Any] = {
        "deepseek_api_key_dev": "sk-dev-1111",
        "deepseek_api_key_standby": "sk-standby-2222",
        "deepseek_max_retries": 1,
        "deepseek_timeout_connect_s": 1.0,
        "deepseek_timeout_read_s": 2.0,
        "deepseek_timeout_total_s": 5.0,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, app_env="test", **defaults)


def _completion(content: str = "你好") -> ChatCompletion:
    """构造一个标准的 ChatCompletion 对象。

    参数：
        content: 助手回复内容。

    返回：
        SDK 的 ChatCompletion 模型；用 model_validate 直接构造，不经过 HTTP。
    """

    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "deepseek-flash",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_cache_hit_tokens": 4,
                "prompt_cache_miss_tokens": 6,
            },
        }
    )


class _ScriptedRequest:
    """按脚本返回结果或抛异常的假 _request。

    Attributes:
        _actions: 依次消费的动作；ChatCompletion 表示成功，Exception 表示失败。
        keys: 每次调用收到的 Key，用于断言是否切换了 Key。
    """

    def __init__(self, *actions: ChatCompletion | Exception) -> None:
        """保存动作序列。

        参数：
            actions: 依次执行的动作。
        """

        self._actions = list(actions)
        self.keys: list[ApiKey] = []

    async def __call__(
        self,
        key: ApiKey,
        messages: object,
        temperature: float,
        response_format: dict[str, str] | None = None,
    ) -> ChatCompletion:
        """模拟一次请求。

        参数：
            key: 本次使用的 Key。
            messages: 消息列表，本假实现不使用。
            temperature: 采样温度，本假实现不使用。

        返回：
            下一个动作是 ChatCompletion 时返回它。

        异常：
            下一个动作是 Exception 时抛出它。
        """

        self.keys.append(key)
        action = self._actions.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


async def test_retries_on_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """429 应该重试，第二次成功。"""

    client = DeepSeekClient(_settings())
    fake = _ScriptedRequest(
        UpstreamFailureError(FailureKind.RATE_LIMIT, status=429, retry_after=0.0),
        _completion(),
    )
    monkeypatch.setattr(client, "_request", fake)

    try:
        result = await client.chat([{"role": "user", "content": "hi"}], purpose=KeyPurpose.DEV)
    finally:
        await client.aclose()

    assert result.content == "你好"
    assert len(fake.keys) == 2


async def test_401_switches_to_standby_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """401 之后必须换 standby，而不是原样重试。"""

    client = DeepSeekClient(_settings())
    fake = _ScriptedRequest(UpstreamFailureError(FailureKind.AUTH, status=401), _completion())
    monkeypatch.setattr(client, "_request", fake)

    try:
        result = await client.chat([{"role": "user", "content": "hi"}], purpose=KeyPurpose.DEV)
    finally:
        await client.aclose()

    assert result.key_alias == "standby"
    assert [key.alias for key in fake.keys] == ["dev", "standby"]


async def test_400_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """参数错误重试没有意义，必须只调用一次。"""

    client = DeepSeekClient(_settings())
    fake = _ScriptedRequest(UpstreamFailureError(FailureKind.CLIENT, status=400))
    monkeypatch.setattr(client, "_request", fake)

    try:
        with pytest.raises(InvalidArgumentError):
            await client.chat([{"role": "user", "content": "hi"}], purpose=KeyPurpose.DEV)
    finally:
        await client.aclose()

    assert len(fake.keys) == 1


async def test_timeout_raises_upstream_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """读超时重试耗尽后，必须抛 UpstreamTimeoutError。"""

    client = DeepSeekClient(_settings())
    fake = _ScriptedRequest(
        UpstreamFailureError(FailureKind.TIMEOUT),
        UpstreamFailureError(FailureKind.TIMEOUT),
    )
    monkeypatch.setattr(client, "_request", fake)

    try:
        with pytest.raises(UpstreamTimeoutError):
            await client.chat([{"role": "user", "content": "hi"}], purpose=KeyPurpose.DEV)
    finally:
        await client.aclose()

    # max_retries=1 -> 总共 2 次
    assert len(fake.keys) == 2


async def test_usage_and_cost_are_extracted(monkeypatch: pytest.MonkeyPatch) -> None:
    """usage 必须包含缓存命中，成本必须大于 0。"""

    client = DeepSeekClient(_settings())
    fake = _ScriptedRequest(_completion())
    monkeypatch.setattr(client, "_request", fake)

    try:
        result = await client.chat([{"role": "user", "content": "hi"}], purpose=KeyPurpose.DEV)
    finally:
        await client.aclose()

    assert result.usage.prompt_tokens == 10
    assert result.usage.completion_tokens == 5
    assert result.usage.cache_hit_tokens == 4
    assert result.usage.total_tokens == 15
    assert result.cost_cny > 0
