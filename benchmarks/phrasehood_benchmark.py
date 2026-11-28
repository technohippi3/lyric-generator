"""Compare lightweight phrase-hood reranking weights on grouped oronym candidates."""

from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path

from lyric_engine.fluency import FrequencyTable, NGramFluency
from lyric_engine.oronyms import OronymSearcher
from lyric_engine.pronunciation import PronunciationResolver
from benchmarks.oronym_benchmark import group_matches, normalize_reading
from lyric_engine.phrasehood import PHRASEHOOD_V1

PROFILES = {
    "phrasehood_v1": {key: PHRASEHOOD_V1[key] for key in ("fluency", "words", "transform")},
    "balanced": {"fluency": 0.60, "words": 0.50, "transform": 1.00},
    "commonest_words": {"fluency": 0.85, "words": 0.30, "transform": 1.00},
}


def rank_of(results, accepted):
    for item in results:
        if group_matches(item, accepted):
            return item["rank"]
    return None


def rerank(results, weights):
    rows = []
    for item in results:
        row = copy.copy(item)
        row["phrasehood_cost"] = (
            weights["fluency"] * item["fluency_cost"]
            + weights["words"] * max(0, len(item["words"]) - 1)
            + weights["transform"] * item["transformation_cost"]
        )
        rows.append(row)
    rows.sort(key=lambda item: (0 if item["boundary_relation"] == "resegmented" else 1, item["phrasehood_cost"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def summarize(rows, key):
    ranks = [row[key] for row in rows]
    hits = sum(rank is not None and rank <= 10 for rank in ranks)
    rr = [1 / rank if rank is not None and rank <= 10 else 0 for rank in ranks]
    return {"cases": len(rows), "recall_at_10": hits / len(rows), "mrr": sum(rr) / len(rows)}


def main():
    fixture = json.loads(Path("benchmarks/fixtures/oronym_pairs_62_external.json").read_text())
    fluency = NGramFluency(FrequencyTable.from_wordfreq(), use_transitions=True)
    searcher = OronymSearcher(fluency=fluency)
    resolver = PronunciationResolver(searcher.lexicon)
    rows = []
    for pair in fixture["pairs"]:
        if pair["category"] == "missing":
            continue
        for source, target in ((pair["a"], pair["b"]), (pair["b"], pair["a"])):
            if resolver.pronounce(source).unknown_words or resolver.pronounce(target).unknown_words:
                continue
            accepted = [normalize_reading(target)]
            output = searcher.search(source, mode="exact" if pair["category"] == "exact" else "connected-speech", max_results=50, max_transformations=2)
            row = {"source": source, "target": target, "category": pair["category"], "base_rank": rank_of(output["results"], accepted)}
            for name, weights in PROFILES.items():
                row[name + "_rank"] = rank_of(rerank(output["results"], weights), accepted)
            rows.append(row)
    result = {"base": summarize(rows, "base_rank"), "profiles": {}}
    for subset_name, subset in (("exact", [r for r in rows if r["category"] == "exact"]), ("connected", [r for r in rows if r["category"] == "connected"])):
        result["base_" + subset_name] = summarize(subset, "base_rank")
    for name in PROFILES:
        result["profiles"][name] = {
            "overall": summarize(rows, name + "_rank"),
            "exact": summarize([r for r in rows if r["category"] == "exact"], name + "_rank"),
            "connected": summarize([r for r in rows if r["category"] == "connected"], name + "_rank"),
            "weights": PROFILES[name],
        }
    result["cases"] = rows
    payload = json.dumps(result, indent=2)
    Path("benchmarks/results/oronym-phrasehood-rerank.json").write_text(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
