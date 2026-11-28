"""Benchmark exact and connected-speech oronym retrieval."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from lyric_engine.fluency import NGramFluency
from lyric_engine.oronyms import OronymSearcher
from lyric_engine.pronunciation import PronunciationResolver, normalize_word


def normalize_reading(text: str) -> tuple[str, ...]:
    return tuple(normalize_word(part) for part in text.replace("-", " ").split())


def group_readings(item: dict) -> list[str]:
    readings = [item["reading"]]
    readings.extend(item.get("orthographic_variants", []))
    readings.extend(item.get("surface_readings", []))
    readings.extend(member["reading"] for member in item.get("members", []))
    return list(dict.fromkeys(readings))


def group_matches(item: dict, accepted: list[tuple[str, ...]]) -> bool:
    normalized = {normalize_reading(reading) for reading in group_readings(item)}
    return any(target in normalized for target in accepted)


def evaluate_fixture(
    fixture_path: str | Path,
    max_results: int = 10,
    use_transitions: bool = True,
    connected: bool = True,
    unigram_path: str | None = None,
    bigram_path: str | None = None,
) -> dict:
    fixture = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    frequency_backend = "bootstrap"
    if unigram_path or bigram_path:
        fluency = NGramFluency.from_csvs(unigram_path, bigram_path if use_transitions else None)
        frequency_backend = "external-csv"
    else:
        try:
            from lyric_engine.fluency import FrequencyTable
            fluency = NGramFluency(FrequencyTable.from_wordfreq(), use_transitions=use_transitions)
            frequency_backend = "optional-wordfreq"
        except RuntimeError:
            fluency = NGramFluency(use_transitions=use_transitions)
    searcher = OronymSearcher(fluency=fluency)
    resolver = PronunciationResolver(searcher.lexicon)
    alternates = fixture.get("acceptable_alternates", {})

    cases = []
    for pair_index, pair in enumerate(fixture["pairs"]):
        for direction, source, target in (("forward", pair["a"], pair["b"]), ("reverse", pair["b"], pair["a"])):
            mode = "exact" if pair["category"] == "exact" or not connected else "connected-speech"
            started = time.perf_counter()
            output = searcher.search(source, mode=mode, max_results=max_results, max_transformations=2)
            latency = time.perf_counter() - started
            started_baseline = time.perf_counter()
            baseline = searcher.search(source, mode="exact", max_results=max_results, max_transformations=0)
            baseline_latency = time.perf_counter() - started_baseline
            source_unknown = list(resolver.pronounce(source).unknown_words)
            target_unknown = list(resolver.pronounce(target).unknown_words)
            lexicon_coverable = not source_unknown and not target_unknown

            accepted = [normalize_reading(target)] + [normalize_reading(text) for text in alternates.get(source, [])]
            rank = None
            matched = None
            for item in output["results"]:
                if group_matches(item, accepted):
                    rank = item["rank"]
                    matched = item
                    break
            false_positive_groups = [
                item["reading"]
                for item in output["results"][:max_results]
                if item["boundary_relation"] == "resegmented" and not group_matches(item, accepted)
            ]
            cases.append(
                {
                    "pair_index": pair_index,
                    "direction": direction,
                    "category": pair["category"],
                    "source": source,
                    "expected": target,
                    "accepted": [" ".join(item) for item in accepted],
                    "rank": rank,
                    "reciprocal_rank": 1.0 / rank if rank else 0.0,
                    "found_at_10": rank is not None and rank <= 10,
                    "source_unknown_words": source_unknown,
                    "target_unknown_words": target_unknown,
                    "lexicon_coverable": lexicon_coverable,
                    "processes": pair.get("processes", []),
                    "raw_candidate_count": output.get("raw_candidate_count", 0),
                    "group_count": output.get("group_count", 0),
                    "resegmented_group_count": output.get("resegmented_group_count", 0),
                    "seam_preserving_group_count": output.get("seam_preserving_group_count", 0),
                    "false_positive_resegmentations_at_10": len(false_positive_groups),
                    "latency_seconds": latency,
                    "baseline_exact": {
                        "raw_candidate_count": baseline.get("raw_candidate_count", 0),
                        "group_count": baseline.get("group_count", 0),
                        "resegmented_group_count": baseline.get("resegmented_group_count", 0),
                        "latency_seconds": baseline_latency,
                    },
                    "top_candidate": output["results"][0]["reading"] if output["results"] else None,
                    "top_candidate_cost": output["results"][0]["cost"] if output["results"] else None,
                    "top_candidate_score": output["results"][0]["score"] if output["results"] else None,
                    "top_candidate_transformation_cost": output["results"][0]["transformation_cost"] if output["results"] else None,
                    "top_readings": [item["reading"] for item in output["results"][:5]],
                    "top_boundary_relations": [item["boundary_relation"] for item in output["results"][:5]],
                    "false_positive_examples": false_positive_groups[:5],
                    "matched_transformations": matched["transformations"] if matched else [],
                }
            )

    negative_controls = []
    for control in fixture.get("negative_controls", []):
        text = control["text"]
        exact = searcher.search(text, mode="exact", max_results=max_results, max_transformations=0)
        connected_output = searcher.search(text, mode="connected-speech", max_results=max_results, max_transformations=2)
        negative_controls.append(
            {
                "text": text,
                "notes": control.get("notes", ""),
                "exact": {
                    "raw_candidate_count": exact.get("raw_candidate_count", 0),
                    "group_count": exact.get("group_count", 0),
                    "resegmented_group_count": exact.get("resegmented_group_count", 0),
                    "top": [item["reading"] for item in exact["results"][:5]],
                    "top_score": exact["results"][0]["score"] if exact["results"] else 0.0,
                    "top_cost": exact["results"][0]["cost"] if exact["results"] else None,
                },
                "connected": {
                    "raw_candidate_count": connected_output.get("raw_candidate_count", 0),
                    "group_count": connected_output.get("group_count", 0),
                    "resegmented_group_count": connected_output.get("resegmented_group_count", 0),
                    "top": [item["reading"] for item in connected_output["results"][:5]],
                    "top_score": connected_output["results"][0]["score"] if connected_output["results"] else 0.0,
                    "top_cost": connected_output["results"][0]["cost"] if connected_output["results"] else None,
                },
            }
        )

    def summarize(rows: list[dict]) -> dict:
        return {
            "cases": len(rows),
            "recall_at_10": sum(row["found_at_10"] for row in rows) / len(rows) if rows else 0.0,
            "mrr": statistics.mean(row["reciprocal_rank"] for row in rows) if rows else 0.0,
            "mean_raw_candidate_count": statistics.mean(row["raw_candidate_count"] for row in rows) if rows else 0.0,
            "mean_group_count": statistics.mean(row["group_count"] for row in rows) if rows else 0.0,
            "mean_resegmented_group_count": statistics.mean(row["resegmented_group_count"] for row in rows) if rows else 0.0,
            "mean_false_positive_resegmentations_at_10": statistics.mean(row["false_positive_resegmentations_at_10"] for row in rows) if rows else 0.0,
            "mean_latency_seconds": statistics.mean(row["latency_seconds"] for row in rows) if rows else 0.0,
            "misses": [
                {"source": row["source"], "expected": row["expected"], "accepted": row["accepted"], "top": row["top_readings"]}
                for row in rows
                if not row["found_at_10"]
            ],
        }

    missing_rows = [row for row in cases if row["category"] == "missing" or not row["lexicon_coverable"]]
    scored_cases = [row for row in cases if row["category"] != "missing" and row["lexicon_coverable"]]
    exact_rows = [row for row in scored_cases if row["category"] == "exact"]
    connected_rows = [row for row in scored_cases if row["category"] == "connected"]
    process_rows = {}
    for row in connected_rows:
        for process in row.get("processes") or ["unclassified"]:
            process_rows.setdefault(process, []).append(row)
    return {
        "fixture": fixture.get("metadata", {}),
        "ranking": {
            "use_transitions": use_transitions,
            "connected_transformations": connected,
            "frequency_backend": frequency_backend,
            "unigram_path": unigram_path,
            "bigram_path": bigram_path,
            "group_scoring": True,
            "resegmentation_prioritized": True,
        },
        "overall": summarize(scored_cases),
        "coverage": {
            "directional_cases": len(cases),
            "scored_cases": len(scored_cases),
            "excluded_missing_or_uncovered_cases": len(missing_rows),
            "lexicon_coverable_rate": len(scored_cases) / len(cases) if cases else 0.0,
            "excluded": [
                {"source": row["source"], "expected": row["expected"], "source_unknown": row["source_unknown_words"], "target_unknown": row["target_unknown_words"]}
                for row in missing_rows
            ],
        },
        "exact": summarize(exact_rows),
        "connected": summarize(connected_rows),
        "by_process": {name: summarize(rows) for name, rows in sorted(process_rows.items())},
        "negative_controls": negative_controls,
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", nargs="?", default="benchmarks/fixtures/oronym_pairs.json")
    parser.add_argument("--max-results", type=int, default=10)
    parser.add_argument("--unigram-path")
    parser.add_argument("--bigram-path")
    parser.add_argument("--unigram-only", action="store_true")
    parser.add_argument("--no-connected", action="store_true", help="disable connected-speech transformations for connected cases")
    parser.add_argument("--output")
    args = parser.parse_args()
    result = evaluate_fixture(
        args.fixture,
        max_results=args.max_results,
        use_transitions=not args.unigram_only,
        connected=not args.no_connected,
        unigram_path=args.unigram_path,
        bigram_path=args.bigram_path,
    )
    payload = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
