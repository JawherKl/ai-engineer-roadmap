"""Paragraph-aware text chunking with a bounded character window and overlap."""
from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")
    text = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip()
    if not text:
        return []
    # Keep paragraphs together where possible; split oversized paragraphs by window.
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
        else:
            start = 0
            while start < len(paragraph):
                end = min(start + chunk_size, len(paragraph))
                if end < len(paragraph):
                    boundary = paragraph.rfind(" ", start + chunk_size // 2, end)
                    if boundary > start:
                        end = boundary
                piece = paragraph[start:end].strip()
                if piece:
                    units.append(piece)
                if end >= len(paragraph):
                    break
                start = max(start + 1, end - overlap)
    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(unit) <= chunk_size:
                current = unit
            else:  # defensive; oversized paragraphs were already split
                current = unit[:chunk_size]
    if current:
        chunks.append(current)
    # Ensure chunks are bounded, and overlap at least the requested suffix/prefix for long docs.
    bounded: list[str] = []
    for chunk in chunks:
        if len(chunk) <= chunk_size:
            bounded.append(chunk)
        else:
            for start in range(0, len(chunk), chunk_size - overlap):
                bounded.append(chunk[start:start + chunk_size])
    return bounded


def chunk_documents(documents: list[dict], chunk_size: int = 700, overlap: int = 100) -> list[dict]:
    result = []
    for doc in documents:
        parts = chunk_text(doc["text"], chunk_size, overlap)
        for index, part in enumerate(parts):
            result.append({"id": f"{doc['id']}::chunk-{index:04d}", "text": part,
                           "metadata": {**doc.get("metadata", {}), "source_id": doc["id"],
                                        "chunk_index": index}})
    return result
