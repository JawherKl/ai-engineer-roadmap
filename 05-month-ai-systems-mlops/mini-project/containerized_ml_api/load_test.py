"""Small async HTTP load test; start the API before running this script."""
from __future__ import annotations
import argparse, asyncio, statistics, time
import httpx

PAYLOAD = {"monthly_fee": 49, "tenure_months": 8, "support_tickets": 4,
           "sessions_per_month": 3, "last_login_days_ago": 27}

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/predict")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1:
        raise SystemExit("requests and concurrency must be positive")
    semaphore = asyncio.Semaphore(args.concurrency)
    durations, errors = [], 0
    async with httpx.AsyncClient(timeout=10) as client:
        async def send_one():
            nonlocal errors
            async with semaphore:
                start = time.perf_counter()
                try:
                    response = await client.post(args.url, json=PAYLOAD)
                    if response.status_code != 200:
                        errors += 1
                    else:
                        durations.append((time.perf_counter() - start) * 1000)
                except httpx.HTTPError:
                    errors += 1
        wall = time.perf_counter()
        await asyncio.gather(*(send_one() for _ in range(args.requests)))
        elapsed = time.perf_counter() - wall
    if durations:
        ordered = sorted(durations)
        p95 = ordered[min(len(ordered)-1, int(0.95 * len(ordered)))]
        print({"requests": args.requests, "success": len(durations), "errors": errors,
               "error_rate": round(errors / args.requests, 4),
               "throughput_rps": round(len(durations) / elapsed, 2),
               "latency_p50_ms": round(statistics.median(durations), 2),
               "latency_p95_ms": round(p95, 2), "wall_seconds": round(elapsed, 3)})
    else:
        print({"requests": args.requests, "success": 0, "errors": errors})

if __name__ == "__main__":
    asyncio.run(main())
