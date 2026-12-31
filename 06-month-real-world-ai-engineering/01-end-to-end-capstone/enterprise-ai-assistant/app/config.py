from __future__ import annotations
import os
from pathlib import Path

APP_NAME = os.getenv("APP_NAME", "enterprise-ai-assistant")
DEFAULT_TENANT_ID = os.getenv("DEFAULT_TENANT_ID", "demo")
MAX_AGENT_STEPS = max(1, min(int(os.getenv("MAX_AGENT_STEPS", "4")), 8))
RETRIEVAL_TOP_K = max(1, min(int(os.getenv("RETRIEVAL_TOP_K", "4")), 10))
CACHE_TTL_SECONDS = max(0, int(os.getenv("CACHE_TTL_SECONDS", "60")))
GENERATOR_PROVIDER = os.getenv("GENERATOR_PROVIDER", "extractive").lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5-mini")
MONTH4_ROOT = os.getenv("MONTH4_ROOT", "")
MONTH5_MODEL_API_URL = os.getenv("MONTH5_MODEL_API_URL", "").rstrip("/")
MONTH5_MODEL_API_TIMEOUT_SECONDS = float(os.getenv("MONTH5_MODEL_API_TIMEOUT_SECONDS", "2.0"))
PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
KNOWLEDGE_BASE_DIR = PROJECT_DIR / "knowledge_base"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
