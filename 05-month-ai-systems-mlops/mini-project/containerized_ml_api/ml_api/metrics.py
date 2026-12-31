from prometheus_client import Counter, Histogram, Gauge

REQUESTS = Counter("ml_api_requests_total", "HTTP requests received", ["method", "route", "status"])
ERRORS = Counter("ml_api_request_errors_total", "HTTP requests with 4xx/5xx responses", ["route", "status"])
LATENCY = Histogram("ml_api_request_latency_seconds", "HTTP request latency", ["method", "route"],
                    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
PREDICTIONS = Counter("ml_api_predictions_total", "Number of predictions returned", ["model_version", "class"])
MODEL_READY = Gauge("ml_api_model_ready", "Whether a model is loaded and ready")
