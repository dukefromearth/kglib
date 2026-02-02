from __future__ import annotations

import os
from typing import Any, List


def _set_openai_env(base_url: str, api_key: str) -> None:
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_API_KEY"] = api_key


def evaluate_rag(
    dataset: Any,
    llm_model: str = "mistralai/ministral-3-14b-reasoning",
    embedding_model: str = "text-embedding-nomic-embed-text-v1.5",
    base_url: str = "http://localhost:1234/v1",
    api_key: str = "local",
) -> dict:
    """Evaluate a RAG dataset using Ragas 0.4+ APIs.

    Ragas >=0.4 expects concrete LLM/embedding clients instead of the older
    ``llm_model`` string argument. We build OpenAI-compatible clients pointed at
    LM Studio (or any OpenAI-compatible endpoint) so evaluation works locally.
    """

    try:
        from ragas import evaluate
        from ragas.metrics import faithfulness, context_precision, context_recall
        from ragas.llms import llm_factory
        from ragas.embeddings import OpenAIEmbeddings
        import ragas.llms.base as ragas_llms_base
        import instructor
        from openai import OpenAI
        import datasets
    except Exception as exc:  # pragma: no cover
        raise ImportError("ragas, datasets, and openai are required. Install with: pip install 'kglib[eval]'") from exc

    # Keep environment variables for any downstream tooling that relies on them
    _set_openai_env(base_url, api_key)

    def _normalize_row(row: dict) -> dict:
        """Massage legacy dataset fields into the Ragas 0.4 schema."""
        if isinstance(row.get("ground_truth"), list):
            gt = row["ground_truth"]
            row["ground_truth"] = gt[0] if gt else ""
        if isinstance(row.get("reference"), list):
            ref = row["reference"]
            row["reference"] = ref[0] if ref else ""
        if isinstance(row.get("contexts"), str):
            row["contexts"] = [row["contexts"]]
        return row

    if isinstance(dataset, list):
        dataset = datasets.Dataset.from_list([_normalize_row(item) for item in dataset])
    elif hasattr(dataset, "map"):  # huggingface Dataset
        dataset = dataset.map(_normalize_row)

    # LM Studio rejects response_format={"type": "json_object"}; force Instructor to use
    # the JSON Schema mode instead when patching OpenAI-compatible clients.
    _orig_get_client = getattr(ragas_llms_base, "_get_instructor_client", None)

    def _json_schema_client(client, provider):
        if provider.lower() == "openai":
            return instructor.from_openai(client, mode=instructor.Mode.JSON_SCHEMA)
        if _orig_get_client:
            return _orig_get_client(client, provider)
        raise ValueError("No instructor client patch available")

    ragas_llms_base._get_instructor_client = _json_schema_client

    client = OpenAI(base_url=base_url, api_key=api_key)
    llm = llm_factory(llm_model, client=client)
    embeddings = OpenAIEmbeddings(client=client, model=embedding_model)

    metrics = [faithfulness, context_precision, context_recall]
    result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
    return result.to_pandas().to_dict(orient="list")
