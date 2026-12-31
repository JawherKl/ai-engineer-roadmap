from __future__ import annotations
from pathlib import Path
import hashlib


def load_markdown_documents(directory: str | Path) -> list[dict]:
    directory = Path(directory)
    documents = []
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        source_id = path.name
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        documents.append({"id": source_id, "text": text,
                          "metadata": {"source": source_id, "checksum": checksum,
                                       "file_type": "markdown"}})
    return documents
