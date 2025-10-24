import os
import json
import dataclasses
from pathlib import Path
from datetime import datetime
from typing import Any

# === CONFIG: update these paths if needed ===
OPENAI_KEY_PATH = r"D:\desktop\Key_GEN_AI.txt"
EVAL_JSON = Path(__file__).parent / "data" / "eval_dataset.json"
OUT_DIR = Path(__file__).parent / "artifacts"
OUT_DIR.mkdir(exist_ok=True)

# === 1) Load OpenAI key BEFORE importing ragas/langchain/etc ===
with open(OPENAI_KEY_PATH, "r", encoding="utf-8") as f:
    OPENAI_API_KEY = f.read().strip()

# Important canonical var name
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# === 2) Now import the libraries that may create LLMs ===
from datasets import load_dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

# IMPORT your guardrails function — ensure main.py doesn't itself require OPENAI env later
from main import answer_query_with_guardrails

# === Helper: robust JSON serializer for custom objects ===
def _serialize_for_json(obj: Any):
    """
    Convert various possible objects (including custom EvaluationResult) to JSON-serializable primitives.
    """
    # primitives
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    # lists/tuples
    if isinstance(obj, (list, tuple)):
        return [_serialize_for_json(o) for o in obj]
    # dicts
    if isinstance(obj, dict):
        return {str(k): _serialize_for_json(v) for k, v in obj.items()}

    # common object helpers
    if hasattr(obj, "to_dict") and callable(getattr(obj, "to_dict")):
        try:
            return _serialize_for_json(obj.to_dict())
        except Exception:
            pass
    if hasattr(obj, "as_dict") and callable(getattr(obj, "as_dict")):
        try:
            return _serialize_for_json(obj.as_dict())
        except Exception:
            pass
    # pydantic .dict()
    if hasattr(obj, "dict") and callable(getattr(obj, "dict")):
        try:
            return _serialize_for_json(obj.dict())
        except Exception:
            pass
    # dataclasses
    try:
        if dataclasses.is_dataclass(obj):
            return _serialize_for_json(dataclasses.asdict(obj))
    except Exception:
        pass
    # __dict__ fallback
    try:
        if hasattr(obj, "__dict__"):
            return _serialize_for_json(obj.__dict__)
    except Exception:
        pass
    # final fallback -> string
    try:
        return str(obj)
    except Exception:
        return "<unserializable>"

# === Main functions ===
def generate_predictions(dataset_path: str):
    ds = load_dataset("json", data_files=dataset_path)["train"]
    out = []
    for ex in ds:
        q = ex.get("question") or ex.get("query") or ""
        print("Querying:", q)
        res = answer_query_with_guardrails(q)
        # Save LLM answer and retrieved contexts (fields ragas expects)
        # Some versions expect 'prediction' or 'response' — we keep 'response'
        ex["response"] = res.get("answer", "") if isinstance(res, dict) else ""
        ex["retrieved_contexts"] = res.get("sources", []) if isinstance(res, dict) else []
        out.append(ex)
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_path = OUT_DIR / f"predictions_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Predictions written to", out_path)
    return out_path

def run_evaluation(predictions_path: str):
    dataset = load_dataset("json", data_files=str(predictions_path))["train"]
    print("Running evaluation with ragas...")
    results = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])

    # Debug: print type so you know what returned
    print("DEBUG: results type:", type(results))

    # Convert to primitives (dict/list/str/number)
    serializable_results = _serialize_for_json(results)

    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_path = OUT_DIR / f"results_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)

    print("Evaluation done. Results saved to", out_path)
    return serializable_results

# === CLI entrypoint ===
if __name__ == "__main__":
    preds = generate_predictions(str(EVAL_JSON))
    run_evaluation(str(preds))
