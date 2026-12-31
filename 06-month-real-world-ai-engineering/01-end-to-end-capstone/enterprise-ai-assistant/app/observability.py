from __future__ import annotations
import threading, time
from collections import defaultdict

class Observability:
    """Bounded-cardinality in-memory metrics for local learning only."""
    def __init__(self):
        self._lock = threading.Lock()
        self.requests = defaultdict(int)
        self.errors = defaultdict(int)
        self.latencies = defaultdict(list)
        self.agent_steps = 0
        self.fallbacks = 0
        self.cost_estimate_usd = 0.0

    def observe_request(self, route: str, status: int, duration_seconds: float):
        with self._lock:
            self.requests[route] += 1
            if status >= 400:
                self.errors[route] += 1
            bucket = self.latencies[route]
            bucket.append(max(0.0, duration_seconds))
            if len(bucket) > 2000:
                del bucket[:1000]

    def add_steps(self, count: int):
        with self._lock: self.agent_steps += count

    def add_fallback(self):
        with self._lock: self.fallbacks += 1

    def add_cost(self, amount: float):
        with self._lock: self.cost_estimate_usd += max(0.0, amount)

    def prometheus_text(self) -> str:
        with self._lock:
            lines = ["# TYPE assistant_requests_total counter"]
            for route, count in sorted(self.requests.items()):
                safe = route.replace('"', '')
                lines.append(f'assistant_requests_total{{route="{safe}"}} {count}')
            lines.append("# TYPE assistant_errors_total counter")
            for route, count in sorted(self.errors.items()):
                safe = route.replace('"', '')
                lines.append(f'assistant_errors_total{{route="{safe}"}} {count}')
            lines += ["# TYPE assistant_agent_steps_total counter", f"assistant_agent_steps_total {self.agent_steps}",
                      "# TYPE assistant_fallbacks_total counter", f"assistant_fallbacks_total {self.fallbacks}",
                      "# TYPE assistant_estimated_cost_usd_total counter", f"assistant_estimated_cost_usd_total {self.cost_estimate_usd:.6f}"]
            for route, values in sorted(self.latencies.items()):
                safe = route.replace('"', '')
                if values:
                    lines.append(f'assistant_request_latency_seconds_count{{route="{safe}"}} {len(values)}')
                    lines.append(f'assistant_request_latency_seconds_sum{{route="{safe}"}} {sum(values):.6f}')
            return "\n".join(lines) + "\n"

OBSERVABILITY = Observability()
