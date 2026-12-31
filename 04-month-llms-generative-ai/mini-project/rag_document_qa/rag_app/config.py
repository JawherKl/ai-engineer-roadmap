from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
KNOWLEDGE_BASE_DIR = PROJECT_DIR / "knowledge_base"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
INDEX_PATH = ARTIFACTS_DIR / "index"
