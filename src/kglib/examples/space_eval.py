from __future__ import annotations

import json
from pathlib import Path

from kglib.eval.ragas_eval import evaluate_rag

DATASET = Path(__file__).parent / "data" / "space" / "golden_space_eval.json"


def main() -> None:
    if not DATASET.exists():
        print(f"Dataset not found: {DATASET}")
        return
    data = json.loads(DATASET.read_text())
    try:
        result = evaluate_rag(data, llm_model="mistralai/ministral-3-14b-reasoning", base_url="http://localhost:1234/v1")
    except Exception as exc:
        print(f"Evaluation failed (need LM Studio/OpenAI-compatible endpoint): {exc}")
        return
    print("RAG evaluation metrics:")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
