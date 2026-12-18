# 文件：scripts/mock_upstream.py
"""本地 mock 上游：不花钱验证流式、思考字段、并发和熔断。"""

import asyncio
import json
import time

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse

app = FastAPI()


def chunk(delta: dict, finish_reason: str | None = None) -> dict:
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "deepseek-flash",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


@app.post("/chat/completions")
@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    text = json.dumps(body, ensure_ascii=False)
    print(text)
    print(type(text))
    print("FAIL_MOCK" in text)
    if "FAIL_MOCK" in text:
        print("mock failure")
        raise HTTPException(status_code=500, detail="mock failure")

    use_reasoning = "MOCK_REASONING" in text
    slow = "SLOW_MOCK" in text

    async def events():
        if slow:
            await asyncio.sleep(2.0)
        await asyncio.sleep(0.05)

        if use_reasoning:
            yield (
                "data: "
                + json.dumps(chunk({"reasoning_content": "这是 mock 思考"}), ensure_ascii=False)
                + "\n\n"
            )
            await asyncio.sleep(0.02)

        for piece in ("这是", " mock ", "回答"):
            yield "data: " + json.dumps(chunk({"content": piece}), ensure_ascii=False) + "\n\n"
            await asyncio.sleep(0.02)

        yield "data: " + json.dumps(chunk({}, finish_reason="stop"), ensure_ascii=False) + "\n\n"

        yield (
            "data: "
            + json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": "deepseek-flash",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 6,
                        "total_tokens": 16,
                        "prompt_cache_hit_tokens": 2,
                        "prompt_cache_miss_tokens": 8,
                    },
                },
                ensure_ascii=False,
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=9999, log_level="warning")
