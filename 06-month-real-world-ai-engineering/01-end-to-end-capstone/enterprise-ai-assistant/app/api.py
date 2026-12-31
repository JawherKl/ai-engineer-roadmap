from __future__ import annotations
import logging, time, uuid
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import PlainTextResponse
from .agent import EnterpriseAgent
from .cache import TTLCache
from .config import APP_NAME, DEFAULT_TENANT_ID, PROJECT_DIR, GENERATOR_PROVIDER, MAX_AGENT_STEPS, RETRIEVAL_TOP_K, CACHE_TTL_SECONDS, MONTH4_ROOT, MONTH5_MODEL_API_URL, MONTH5_MODEL_API_TIMEOUT_SECONDS
from .month5_client import Month5ModelClient
from .providers import build_answerer
from .retrieval import build_retriever
from .tools import Principal, ToolRegistry
from .schemas import ChatRequest, ChatResponse, ApprovalResponse
from .observability import OBSERVABILITY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")


def create_app(agent: EnterpriseAgent | None = None) -> FastAPI:
    app = FastAPI(title=APP_NAME, version="1.0.0", description="Enterprise RAG assistant with bounded tools and human approval.")
    if agent is None:
        repo_root = Path(__file__).resolve().parents[4]
        month4_value = MONTH4_ROOT or None
        retriever = build_retriever(repo_root, month4_value, PROJECT_DIR / "knowledge_base")
        answerer = build_answerer(GENERATOR_PROVIDER)
        tools = ToolRegistry(month5_client=Month5ModelClient(MONTH5_MODEL_API_URL, MONTH5_MODEL_API_TIMEOUT_SECONDS))
        agent = EnterpriseAgent(retriever, answerer, tools, TTLCache(ttl_seconds=CACHE_TTL_SECONDS), MAX_AGENT_STEPS, RETRIEVAL_TOP_K)
    app.state.agent = agent

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            OBSERVABILITY.observe_request(request.url.path if request.url.path in {"/v1/chat", "/v1/model", "/health/live", "/health/ready", "/metrics"} else "other",
                                          status, time.perf_counter()-start)

    def principal(tenant_id: str, user_id: str, roles: str) -> Principal:
        # Demo-only identity parsing. Replace with verified OIDC/JWT claims in production.
        if not tenant_id or not user_id or len(tenant_id) > 128 or len(user_id) > 128:
            raise HTTPException(status_code=401, detail="valid tenant and user identity required")
        role_values = tuple(sorted({r.strip().lower() for r in roles.split(",") if r.strip()})) or ("customer",)
        return Principal(tenant_id, user_id, role_values)

    @app.get("/health/live")
    async def live(): return {"status": "alive"}

    @app.get("/health/ready")
    async def ready():
        return {"status": "ready", "retriever": app.state.agent.retriever.name,
                "generator": getattr(app.state.agent.answerer, "name", "unknown"),
                "month5_configured": bool(MONTH5_MODEL_API_URL)}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(): return OBSERVABILITY.prometheus_text()

    @app.get("/v1/model")
    async def model_info():
        return {"application": APP_NAME, "retriever": app.state.agent.retriever.name,
                "generator": getattr(app.state.agent.answerer, "name", "unknown"),
                "max_steps": app.state.agent.max_steps}

    @app.post("/v1/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest, request: Request,
                   x_tenant_id: str = Header(DEFAULT_TENANT_ID),
                   x_user_id: str = Header("customer-001"),
                   x_roles: str = Header("customer,support")):
        identity = principal(x_tenant_id, x_user_id, x_roles)
        try:
            result = app.state.agent.chat(payload.message, identity, request.state.request_id)
            return ChatResponse(**result)
        except Exception as exc:
            logging.getLogger(APP_NAME).exception("chat_request_failed")
            raise HTTPException(status_code=500, detail="assistant request failed") from exc

    @app.post("/v1/actions/{action_id}/approve", response_model=ApprovalResponse)
    async def approve(action_id: str, request: Request,
                      x_tenant_id: str = Header(DEFAULT_TENANT_ID),
                      x_user_id: str = Header("customer-001"),
                      x_roles: str = Header("customer,support")):
        identity = principal(x_tenant_id, x_user_id, x_roles)
        try:
            return ApprovalResponse(**app.state.agent.approve(action_id, identity, request.state.request_id))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail="action belongs to another principal") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return app

app = create_app()
