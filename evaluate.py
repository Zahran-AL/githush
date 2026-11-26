"""Run the portfolio benchmark and save evidence for manual grounding review."""

import argparse
import json
import statistics
from dataclasses import asdict

from rag import (
    CHAT_MODEL,
    EMBED_MODEL,
    MIN_SIMILARITY,
    ROOT,
    TOP_K,
    Index,
    RagError,
    ask,
)

CASES_PATH = ROOT / "eval_questions.json"
RESULTS_PATH = ROOT / ".data" / "evaluation.json"


def source_matches(url: str, expected: str) -> bool:
    if "#" in expected:
        return url.endswith(f"/{expected}")
    return url.split("#", 1)[0].endswith(f"/{expected}")


def evaluate(selected_ids: list[str]) -> None:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if selected_ids:
        cases = [case for case in cases if case["id"] in selected_ids]
        if missing := set(selected_ids) - {case["id"] for case in cases}:
            raise RagError(f"Unknown evaluation cases: {', '.join(sorted(missing))}")

    index = Index.load()
    results = []
    for case in cases:
        answer = ask(case["question"], index)
        citations = answer.cited_chunks
        source = case.get("source")
        rank = next(
            (i for i, hit in enumerate(answer.hits, 1) if source and source_matches(hit.chunk.url, source)),
            None,
        )
        retrieved = rank is not None if source else None
        cited = source and any(source_matches(chunk.url, source) for chunk in citations)
        results.append({
            **case,
            "answer": answer.text,
            "declined": answer.declined,
            "expected_source_rank": rank,
            "expected_source_retrieved": retrieved,
            "expected_source_cited": cited,
            "citations": [asdict(chunk) for chunk in citations],
            "retrieved_passages": [asdict(hit) for hit in answer.hits],
            "retrieval_ms": round(answer.retrieval_ms),
            "generation_ms": round(answer.generation_ms),
        })
        status = f"retrieved={retrieved}, cited={cited}" if source else f"declined={answer.declined}"
        print(f"{case['id']}: {status} ({(answer.retrieval_ms + answer.generation_ms) / 1000:.1f}s)",
              flush=True)

    in_scope = [row for row in results if "source" in row]
    out_of_scope = [row for row in results if "source" not in row]
    summary = {
        "answerable": len(in_scope),
        "out_of_scope": len(out_of_scope),
        "expected_source_hits_at_1": sum(row["expected_source_rank"] == 1 for row in in_scope),
        f"expected_source_hits_at_{TOP_K}": sum(bool(row["expected_source_retrieved"]) for row in in_scope),
        "expected_source_cited": sum(bool(row["expected_source_cited"]) for row in in_scope),
        "correct_declines": sum(row["declined"] for row in out_of_scope),
        "median_latency_ms": statistics.median(
            row["retrieval_ms"] + row["generation_ms"] for row in results
        ),
    }
    output = {
        "embedding_model": EMBED_MODEL,
        "chat_model": CHAT_MODEL,
        "index_built_at": index.built_at,
        "min_similarity": MIN_SIMILARITY,
        "summary": summary,
        "results": results,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    destination = RESULTS_PATH if not selected_ids else RESULTS_PATH.with_name("evaluation-selected.json")
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", default=[], help="Run selected case IDs.")
    args = parser.parse_args()
    try:
        evaluate(args.case)
    except (RagError, OSError) as error:
        raise SystemExit(f"Evaluation failed: {error}") from error
