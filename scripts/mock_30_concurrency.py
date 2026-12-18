# 文件：scripts/mock_30_concurrency.py
"""30 并发打流式接口，统计状态码和首字节时间。"""

import asyncio
import time
from collections import Counter

import httpx

URL = "http://127.0.0.1:8000/v1/chat/stream"
TOKEN = ""
PAYLOAD = {
    "session_id": "sess-mock-conc",
    "messages": [{"role": "user", "content": "MOCK_REASONING 并发"}],
}


async def one(client: httpx.AsyncClient, i: int):
    start = time.perf_counter()
    first = None
    status = None
    body = ""
    try:
        async with client.stream(
            "POST",
            URL,
            json=PAYLOAD,
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "X-Request-ID": f"req_conc_{i}",
            },
        ) as response:
            status = response.status_code
            async for chunk in response.aiter_bytes():
                if first is None:
                    first = time.perf_counter()
                body += chunk.decode("utf-8", errors="replace")
    except Exception as exc:
        return 599, -1.0, time.perf_counter() - start, str(exc)

    total = time.perf_counter() - start
    ttft = (first - start) if first is not None else -1.0
    return status, ttft, total, body, ""


async def main():
    async with httpx.AsyncClient(timeout=30) as client:
        results = await asyncio.gather(*(one(client, i) for i in range(30)))

    statuses = Counter(r[0] for r in results)
    done_count = sum(1 for r in results if "event: done" in r[3])
    usage_count = sum(1 for r in results if "event: usage" in r[3])
    error_count = sum(1 for r in results if "event: error" in r[3])

    valid_ttft = sorted(r[1] for r in results if r[1] >= 0)
    p95 = valid_ttft[int(len(valid_ttft) * 0.95) - 1] if valid_ttft else -1.0

    print("状态码分布:", dict(statuses))
    print("5xx 数量:", sum(1 for r in results if r[0] >= 500))
    print("done 事件数量:", done_count)
    print("usage 事件数量:", usage_count)
    print("error 事件数量:", error_count)
    print("首字节 P95(s):", round(p95, 3))
    valid_ttft = [r[1] for r in results if r[1] >= 0]
    if valid_ttft:
        print("最大首字节时间(s):", round(max(valid_ttft), 3))
    errors = [r[3] for r in results if r[3]]
    if errors:
        print("异常:", errors[:3])


if __name__ == "__main__":
    asyncio.run(main())
