"""Measure positive recovery and negative-control cost for each transformation rule."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from lyric_engine.fluency import FrequencyTable, NGramFluency
from lyric_engine.oronyms import OronymSearcher, TRANSFORM_RULES
from lyric_engine.pronunciation import PronunciationResolver
from benchmarks.oronym_benchmark import group_matches, normalize_reading


def main() -> int:
    external = json.loads(Path("benchmarks/fixtures/oronym_pairs_62_external.json").read_text())
    compact = json.loads(Path("benchmarks/fixtures/oronym_pairs.json").read_text())
    fluency = NGramFluency(FrequencyTable.from_wordfreq(), use_transitions=True)
    searcher = OronymSearcher(fluency=fluency)
    resolver = PronunciationResolver(searcher.lexicon)
    alternates = external.get("acceptable_alternates", {})

    connected_cases = []
    for pair in external["pairs"]:
        if pair["category"] != "connected":
            continue
        for direction, source, target in (("forward", pair["a"], pair["b"]), ("reverse", pair["b"], pair["a"])):
            if resolver.pronounce(source).unknown_words or resolver.pronounce(target).unknown_words:
                continue
            accepted = [normalize_reading(target)] + [normalize_reading(text) for text in alternates.get(source, [])]
            connected_cases.append({"source": source, "target": target, "accepted": accepted, "processes": pair.get("processes", [])})

    def run_case(case, rules):
        output = searcher.search(case["source"], mode="connected-speech", max_results=10, transformations=list(rules), max_transformations=2)
        hit = None
        for item in output["results"]:
            if group_matches(item, case["accepted"]):
                hit = item["rank"]
                break
        return {"hit_at_10": hit is not None and hit <= 10, "rank": hit, "group_count": output["group_count"], "resegmented_group_count": output["resegmented_group_count"]}

    def run_negative(text, rules):
        output = searcher.search(text, mode="connected-speech", max_results=10, transformations=list(rules), max_transformations=2)
        return {
            "group_count": output["group_count"],
            "resegmented_group_count": output["resegmented_group_count"],
            "top": [item["reading"] for item in output["results"][:5]],
            "top_score": output["results"][0]["score"] if output["results"] else 0.0,
        }

    report = {"positive_cases": len(connected_cases), "rules": {}, "all_rules": {}, "no_rules": {}}
    started = time.perf_counter()
    for label, rules in (("all_rules", tuple(TRANSFORM_RULES)), ("no_rules", ())):
        positive = [run_case(case, rules) for case in connected_cases]
        negative = [run_negative(control["text"], rules) for control in compact.get("negative_controls", [])]
        report[label] = {
            "positive_recall_at_10": sum(row["hit_at_10"] for row in positive) / len(positive),
            "mean_positive_groups": statistics.mean(row["group_count"] for row in positive),
            "mean_negative_resegmented_groups": statistics.mean(row["resegmented_group_count"] for row in negative),
            "negative_controls": negative,
        }

    for rule in sorted(TRANSFORM_RULES):
        positive_rows = []
        for case in connected_cases:
            result = run_case(case, (rule,))
            positive_rows.append({**case, **result})
        negative = []
        for control in compact.get("negative_controls", []):
            negative.append({"text": control["text"], **run_negative(control["text"], (rule,))})
        recovered = [row for row in positive_rows if row["hit_at_10"]]
        report["rules"][rule] = {
            "positive_recall_at_10": len(recovered) / len(positive_rows),
            "recovered": [{"source": row["source"], "target": row["target"], "rank": row["rank"], "processes": row["processes"]} for row in recovered],
            "mean_positive_groups": statistics.mean(row["group_count"] for row in positive_rows),
            "mean_positive_resegmented_groups": statistics.mean(row["resegmented_group_count"] for row in positive_rows),
            "mean_negative_resegmented_groups": statistics.mean(row["resegmented_group_count"] for row in negative),
            "negative_controls": negative,
        }
    report["seconds"] = time.perf_counter() - started
    output = json.dumps(report, indent=2)
    Path("benchmarks/results/oronym-rule-cost-benefit.json").write_text(output + "\n")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
