import argparse
import ast
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import nest_asyncio

# RAGAS 0.3 applies nest_asyncio at import time. A plain CLI script has no
# running loop to nest; leaving asyncio untouched avoids Python 3.14 timeout bugs.
# RAGAS_DO_NOT_TRACK is set by the isolated runner; default it off for this script too.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
nest_asyncio.apply = lambda *args, **kwargs: None

from langchain_ollama import ChatOllama, OllamaEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)
from ragas.run_config import RunConfig

API_URL = os.environ.get("RAGAS_API_URL", "http://localhost:8000/api/search")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
DEFAULT_JUDGE_MODEL = os.environ.get("RAGAS_JUDGE_MODEL", "qwen3:8b")
EMBED_MODEL = os.environ.get("RAGAS_EMBED_MODEL", "bge-m3")
GOLDEN = Path(__file__).with_name("golden_set.jsonl")
OUT_CSV = Path(os.environ.get("RAGAS_OUT_CSV", Path(__file__).with_name("baseline_results.csv")))
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))
from app.passage_format import format_passage

RAW_CSV = Path(os.environ.get("RAGAS_RUNTIME_DIR", Path(__file__).with_name(".runtime"))) / "collected_samples.csv"
NO_INFO_MARKER = "does not contain enough information"
METRIC_COLUMNS = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
]


def load_golden() -> list[dict]:
    with GOLDEN.open(encoding="utf-8-sig") as file:
        return [json.loads(line) for line in file if line.strip()]


def check_ollama(model: str) -> None:
    try:
        response = httpx.get(f"{OLLAMA_URL.rstrip('/')}/api/tags", timeout=5)
        response.raise_for_status()
        installed = {item["name"] for item in response.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise RuntimeError(f"Cannot reach local Ollama at {OLLAMA_URL}: {exc}") from exc

    def has_model(requested: str) -> bool:
        return requested in installed or f"{requested}:latest" in installed

    missing = [requested for requested in (model, EMBED_MODEL) if not has_model(requested)]
    if missing:
        raise RuntimeError("Missing local Ollama model(s): " + ", ".join(missing) + ". Install with: ollama pull " + " && ollama pull ".join(missing))


def collect_samples():
    rows, metadata, skipped = [], [], []
    abstain_ok = abstain_total = 0
    hit_ok = hit_total = 0
    latencies = []

    with httpx.Client(timeout=300) as client:
        for item in load_golden():
            started = time.perf_counter()
            response = client.post(API_URL, json={"query": item["question"], "limit": 8})
            response.raise_for_status()
            out = response.json()
            latency = time.perf_counter() - started
            latencies.append(latency)
            hits = out.get("results", [])
            contexts = [format_passage(hit) for hit in hits if hit.get("text")]
            filenames = sorted({hit.get("filename", "") for hit in hits if hit.get("filename")})
            expected_filename = item.get("expected_filename")
            retrieval_hit = bool(expected_filename and expected_filename in filenames)
            if expected_filename:
                hit_total += 1
                hit_ok += int(retrieval_hit)

            answer = out.get("answer", "")
            abstained = not contexts or NO_INFO_MARKER in answer.lower()
            if not item.get("expect_answer", True):
                abstain_total += 1
                abstain_ok += int(abstained)
                continue
            if out.get("answer_error"): 
                skipped.append("{} [answer_error: {}]".format(item["question"], out["answer_error"]))
                continue
            if not contexts:
                skipped.append("{} [no retrieved context]".format(item["question"]))
                continue

            rows.append({
                "user_input": item["question"],
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": item["reference"],
            })
            metadata.append({
                "expected_filename": expected_filename or "",
                "retrieved_filenames": filenames,
                "retrieval_hit": retrieval_hit if expected_filename else None,
                "latency_seconds": round(latency, 3),
            })
    return rows, metadata, skipped, abstain_ok, abstain_total, hit_ok, hit_total, latencies


def load_existing_samples(path: Path):
    frame = pd.read_csv(path)
    rows, metadata, latencies = [], [], []
    for item in frame.to_dict(orient="records"):
        contexts = item.get("retrieved_contexts", [])
        if isinstance(contexts, str):
            contexts = ast.literal_eval(contexts)
        rows.append({
            "user_input": item["user_input"],
            "response": item["response"],
            "retrieved_contexts": contexts,
            "reference": item["reference"],
        })
        filenames = item.get("retrieved_filenames", [])
        if isinstance(filenames, str):
            filenames = ast.literal_eval(filenames)
        expected = item.get("expected_filename", "")
        if pd.isna(expected):
            expected = ""
        metadata.append({
            "expected_filename": expected,
            "retrieved_filenames": filenames,
            "retrieval_hit": item.get("retrieval_hit", None),
            "latency_seconds": item.get("latency_seconds", None),
        })
        latency = item.get("latency_seconds", None)
        if latency is not None and not pd.isna(latency):
            latencies.append(float(latency))
    return rows, metadata, latencies


def print_comparison(current: pd.DataFrame, baseline_path: Path) -> None:
    baseline = pd.read_csv(baseline_path)
    print(f"\n=== Metric delta vs {baseline_path} ===")
    print("metric | baseline | current | delta")
    for metric in METRIC_COLUMNS:
        if metric not in current or metric not in baseline:
            continue
        before = pd.to_numeric(baseline[metric], errors="coerce").mean()
        now = pd.to_numeric(current[metric], errors="coerce").mean()
        delta = now - before
        print(f"{metric} | {before:.3f} | {now:.3f} | {delta:+.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, help="Re-score previously collected samples without calling the search API")
    parser.add_argument("--max-samples", type=int, help="Limit samples for a short smoke check")
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Local Ollama judge model (default: qwen3:8b)")
    parser.add_argument("--compare", type=Path, help="Compare metric means with a previous results CSV")
    parser.add_argument("--collect-only", action="store_true", help="Collect and save synthetic search results without RAGAS scoring")
    args = parser.parse_args()

    check_ollama(args.judge_model)
    print(f"RAGAS version: {importlib.metadata.version('ragas')}")
    if args.input_csv:
        rows, metadata, latencies = load_existing_samples(args.input_csv)
        skipped, abstain_ok, abstain_total, hit_ok, hit_total = [], 0, 0, 0, 0
    else:
        rows, metadata, skipped, abstain_ok, abstain_total, hit_ok, hit_total, latencies = collect_samples()
        RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{**row, **meta} for row, meta in zip(rows, metadata)]).to_csv(RAW_CSV, index=False)
        print(f"Saved collected answerable samples to {RAW_CSV}")
        if args.collect_only:
            RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame([{**row, **meta} for row, meta in zip(rows, metadata)]).to_csv(RAW_CSV, index=False)
            print(f"Saved {len(rows)} answerable samples to {RAW_CSV}")
            print(f"Skipped {len(skipped)} answerable questions; abstention accuracy: {abstain_ok}/{abstain_total}")
            if hit_total:
                print(f"Retrieval hit rate: {hit_ok}/{hit_total}")
            if latencies:
                print(f"Average search latency: {sum(latencies) / len(latencies):.2f}s/query")
            if skipped:
                print("Skipped details:", *skipped, sep="\n- ")
            return
    if args.max_samples is not None:
        if args.max_samples < 1:
            raise ValueError("--max-samples must be at least 1")
        rows = rows[:args.max_samples]
        metadata = metadata[:args.max_samples]
    if not rows:
        raise RuntimeError("No answerable samples had both retrieved context and an Ollama answer.")
    print(f"Scoring {len(rows)} samples; skipped {len(skipped)} answerable samples")

    judge = LangchainLLMWrapper(
        ChatOllama(
            model=args.judge_model,
            base_url=OLLAMA_URL,
            temperature=0,
            num_ctx=8192,
            format="json",
            reasoning=False,
            num_predict=512,
            client_kwargs={"timeout": 600},
            async_client_kwargs={"timeout": 600},
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OllamaEmbeddings(
            model=EMBED_MODEL,
            base_url=OLLAMA_URL,
            client_kwargs={"timeout": 600},
            async_client_kwargs={"timeout": 600},
        )
    )
    metrics = [
        Faithfulness(llm=judge),
        ResponseRelevancy(llm=judge, embeddings=embeddings),
        LLMContextPrecisionWithReference(llm=judge),
        LLMContextRecall(llm=judge),
    ]
    scored = evaluate(
        dataset=EvaluationDataset.from_list(rows),
        metrics=metrics,
        raise_exceptions=True,
        run_config=RunConfig(timeout=600, max_workers=1, max_retries=1, max_wait=1),
    )
    frame: pd.DataFrame = scored.to_pandas()
    for column in ("expected_filename", "retrieved_filenames", "retrieval_hit", "latency_seconds"):
        frame[column] = [item[column] for item in metadata]
    frame.to_csv(OUT_CSV, index=False)

    print("\n=== Mean RAGAS scores ===")
    scores = frame[METRIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    print(scores.mean().round(3))
    print(f"\nNaN counts (judge failures):\n{scores.isna().sum()}")
    hit_rows = [item["retrieval_hit"] for item in metadata if item["retrieval_hit"] is not None]
    if hit_total:
        print(f"\nRetrieval hit rate: {hit_ok}/{hit_total}")
    elif hit_rows:
        print(f"\nRetrieval hit rate: {sum(bool(hit) for hit in hit_rows)}/{len(hit_rows)}")
    if abstain_total:
        print(f"Abstention accuracy: {abstain_ok}/{abstain_total}")
    if latencies:
        print(f"Average search latency: {sum(latencies) / len(latencies):.2f}s/query")
    if skipped:
        print("\nSkipped (no context or Ollama error):", *skipped, sep="\n- ")
    if args.compare:
        print_comparison(frame, args.compare)
    print(f"\nSaved results to {OUT_CSV}")


if __name__ == "__main__":
    main()
