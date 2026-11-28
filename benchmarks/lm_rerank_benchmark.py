"""Compare deterministic and optional causal-LM reranking on oronym fixtures."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import time
from pathlib import Path

from lyric_engine.fluency import FrequencyTable, NGramFluency
from lyric_engine.lm_rerank import CausalLMReranker
from lyric_engine.oronyms import OronymSearcher
from lyric_engine.pronunciation import PronunciationResolver
from benchmarks.oronym_benchmark import group_matches, normalize_reading


def rank_of(output: dict, accepted: list[tuple[str, ...]]) -> int | None:
    for item in output["results"]:
        if group_matches(item, accepted):
            return item["rank"]
    return None


def summarize(rows: list[dict], key: str) -> dict:
    ranks = [row[key] for row in rows]
    hits = sum(rank is not None and rank <= 10 for rank in ranks)
    rr = [1.0 / rank if rank is not None and rank <= 10 else 0.0 for rank in ranks]
    return {"cases": len(rows), "recall_at_10": hits / len(rows) if rows else 0.0, "mrr": statistics.mean(rr) if rows else 0.0}


def evaluate(fixture_path: str | Path, model_name: str, max_results: int, weights: list[float]) -> dict:
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    fluency = NGramFluency(FrequencyTable.from_wordfreq(), use_transitions=True)
    searcher = OronymSearcher(fluency=fluency)
    resolver = PronunciationResolver(searcher.lexicon)
    reranker = CausalLMReranker(model_name)
    alternates = fixture.get("acceptable_alternates", {})
    rows = []
    search_seconds = 0.0
    rerank_seconds = 0.0
    for pair in fixture["pairs"]:
        if pair["category"] == "missing":
            continue
        for direction, source, target in (("forward", pair["a"], pair["b"]), ("reverse", pair["b"], pair["a"])):
            if resolver.pronounce(source).unknown_words or resolver.pronounce(target).unknown_words:
                continue
            accepted = [normalize_reading(target)] + [normalize_reading(text) for text in alternates.get(source, [])]
            mode = "exact" if pair["category"] == "exact" else "connected-speech"
            started = time.perf_counter()
            base = searcher.search(source, mode=mode, max_results=max_results, max_transformations=2)
            search_seconds += time.perf_counter() - started
            row = {
                "source": source,
                "expected": target,
                "category": pair["category"],
                "base_rank": rank_of(base, accepted),
                "base_top": [item["reading"] for item in base["results"][:5]],
            }
            for weight in weights:
                started = time.perf_counter()
                ranked = reranker.rerank_output(copy.deepcopy(base), lm_weight=weight)
                rerank_seconds += time.perf_counter() - started
                key = f"lm_{weight:g}_rank"
                row[key] = rank_of(ranked, accepted)
                if weight == weights[len(weights) // 2]:
                    row["lm_top"] = [item["reading"] for item in ranked["results"][:5]]
            rows.append(row)
    exact = [row for row in rows if row["category"] == "exact"]
    connected = [row for row in rows if row["category"] == "connected"]
    result = {
        "model": model_name,
        "max_candidates_reranked": max_results,
        "base": summarize(rows, "base_rank"),
        "base_exact": summarize(exact, "base_rank"),
        "base_connected": summarize(connected, "base_rank"),
        "weights": {},
        "seconds": {"search": search_seconds, "rerank_all_weights": rerank_seconds},
        "cases": rows,
    }
    for weight in weights:
        key = f"lm_{weight:g}_rank"
        result["weights"][str(weight)] = {
            "overall": summarize(rows, key),
            "exact": summarize(exact, key),
            "connected": summarize(connected, key),
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", nargs="?", default="benchmarks/fixtures/oronym_pairs_62_external.json")
    parser.add_argument("--model", default="distilgpt2")
    parser.add_argument("--max-results", type=int, default=50)
    parser.add_argument("--weights", default="0.5,0.7,1.0")
    parser.add_argument("--output")
    args = parser.parse_args()
    weights = [float(part) for part in args.weights.split(",") if part]
    result = evaluate(args.fixture, args.model, args.max_results, weights)
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
