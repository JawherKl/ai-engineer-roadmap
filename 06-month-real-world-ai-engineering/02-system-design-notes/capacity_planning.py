"""Back-of-envelope sizing calculator; outputs assumptions, not cloud quotes."""
from dataclasses import dataclass

@dataclass
class Capacity:
    daily_active_users: int = 5000
    queries_per_user_per_day: float = 3.0
    peak_to_average: float = 4.0
    avg_request_seconds: float = 2.0
    target_utilization: float = 0.65
    input_tokens: int = 1800
    output_tokens: int = 250

    def calculate(self) -> dict:
        if min(self.daily_active_users, self.queries_per_user_per_day, self.peak_to_average,
               self.avg_request_seconds, self.target_utilization) <= 0:
            raise ValueError("capacity parameters must be positive")
        daily = self.daily_active_users * self.queries_per_user_per_day
        average_rps = daily / 86400
        peak_rps = average_rps * self.peak_to_average
        concurrency = peak_rps * self.avg_request_seconds
        workers = max(1, int((concurrency / self.target_utilization) + 0.999))
        return {"daily_queries": round(daily), "average_rps": round(average_rps, 3),
                "peak_rps": round(peak_rps, 3), "estimated_inflight_requests": round(concurrency, 2),
                "worker_slots_at_target_utilization": workers,
                "daily_input_tokens": int(daily * self.input_tokens),
                "daily_output_tokens": int(daily * self.output_tokens),
                "assumptions": "Approximation using average service time; validate with load tests, provider concurrency, queueing and per-stage latency."}

if __name__ == "__main__":
    from dataclasses import asdict
    print(Capacity().calculate())
