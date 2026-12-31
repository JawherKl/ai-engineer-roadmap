# Model-serving engineering notes

## Lifecycle

1. Train and evaluate outside the serving process.
2. Package model + metadata + feature schema + dependency information.
3. Load the artifact once at process startup, not once per request.
4. Validate request payloads and reject unknown/missing/out-of-range features.
5. Invoke inference with bounded concurrency and batch sizes.
6. Record model version, request ID, latency and outcome.
7. Expose liveness, readiness and telemetry endpoints.

## REST vs gRPC

| Dimension | REST/JSON | gRPC/Protobuf |
|---|---|---|
| Human readability | High | Lower without tooling |
| Schema | OpenAPI / JSON Schema | `.proto` contract |
| Typical use | Public and browser-facing APIs | Internal service-to-service APIs |
| Streaming | Possible with HTTP streaming/WebSockets | First-class streaming modes |
| Starter implementation | Running FastAPI service | Contract only in this repo |

## Async inference

`async def` does not make CPU inference non-blocking. Use a worker pool, task queue, accelerator-aware serving runtime or model server for expensive work. The demo's `run_in_threadpool` keeps synchronous sklearn inference off the event loop. For GPU/LLM inference, use explicit concurrency limits and account for VRAM, batching and cancellation semantics.

## Batching

Batching improves throughput when model execution has fixed overhead, but increases wait time and memory. Enforce maximum batch size, request-body size, deadline and concurrency. A production dynamic batcher also needs a queue timeout and per-request cancellation policy.

## Error handling

- 422: invalid request schema or value.
- 503: model not loaded / service not ready.
- 500: unexpected server-side failure; do not leak stack traces or secrets.
- 429: rate limit exceeded (not included in the starter API).
