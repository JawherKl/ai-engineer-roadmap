from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
for relative in ["01-nlp-basics-attention", "02-transformers-bert-gpt", "04-vector-databases-rag", "implementations",
                 "mini-project/rag_document_qa"]:
    path = str(ROOT / relative)
    if path not in sys.path:
        sys.path.insert(0, path)
