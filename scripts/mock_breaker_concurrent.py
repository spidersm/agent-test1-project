# 文件：scripts/mock_breaker_concurrent.py
import asyncio
import time

import httpx

URL = "http://127.0.0.1:8000/v1/chat/stream"
TOKEN = ""


async def one(client: httpx.AsyncClient, i: int):
    start = time.perf_counter()
    try:
        r = await client.post(
            URL,
            json={
                "session_id": f"sess-fail-{i}",
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers={
                "Authorization": f"Bearer {TOKEN}",
                "X-Request-ID": f"req_fail_{i}",
            },
        )
        return i, r.status_code, time.perf_counter() - start, r.text[:160].replace("\n", " ")
    except Exception as exc:
        return i, 599, time.perf_counter() - start, str(exc)


async def main():
    async with httpx.AsyncClient(timeout=20) as client:
        results = await asyncio.gather(*(one(client, i) for i in range(5)))
    for i, status, elapsed, body in results:
        print(i, status, round(elapsed, 3))
        print(body)


if __name__ == "__main__":
    asyncio.run(main())
