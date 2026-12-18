# 文件：scripts/mock_breaker.py
"""连续触发上游 500，观察熔断打开后是否 1 秒内返回 503。"""

import asyncio
import time

import httpx

URL = "http://127.0.0.1:8000/v1/chat/stream"
TOKEN = ""


async def main():
    async with httpx.AsyncClient(timeout=10) as client:
        for i in range(25):
            start = time.perf_counter()
            try:
                response = await client.post(
                    URL,
                    json={
                        "session_id": f"sess-fail-{i}",
                        "messages": [{"role": "user", "content": "FAIL_MOCK"}],
                    },
                    headers={
                        "Authorization": f"Bearer {TOKEN}",
                        "X-Request-ID": f"req_fail_{i}",
                    },
                )
                elapsed = time.perf_counter() - start
                print(i, response.status_code, round(elapsed, 3))
                print(response.text[:300].replace("\n", " "))
                if response.status_code == 503 and elapsed < 1.0:
                    print("熔断已打开，快速失败生效")
                    break
            except Exception as exc:
                print(i, "异常", round(time.perf_counter() - start, 3), exc)


if __name__ == "__main__":
    asyncio.run(main())
