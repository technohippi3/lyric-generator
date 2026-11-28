"""Seeded contemporary-domain bridge evaluation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from lyric_engine.semantic import expand_wordnet_domain, find_bridges_from_inventories
from benchmarks.semeval_bridge_baseline import exclusions, rank_polysemy, rank_soundalike


def summarize(rows):
    return {
        "cases": len(rows),
        "recall_at_10": sum(1 for r in rows if r["rank"] and r["rank"] <= 10) / len(rows),
        "recall_at_20": sum(1 for r in rows if r["rank"] and r["rank"] <= 20) / len(rows),
        "recall_at_50": sum(1 for r in rows if r["rank"] and r["rank"] <= 50) / len(rows),
        "mrr": statistics.mean(1 / r["rank"] if r["rank"] else 0 for r in rows),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", nargs="?", default="benchmarks/fixtures/contemporary_bridge_seed.json")
    parser.add_argument("--output", default="benchmarks/results/contemporary-bridge-baseline.json")
    args = parser.parse_args()
    fixture = json.loads(Path(args.fixture).read_text())
    rows = []
    for case in fixture["cases"]:
        forms = [case.get("pun", case["target"]), case["target"]]
        excluded = exclusions(*forms)
        inv_a = expand_wordnet_domain(case["id"] + "-a", case["domains"]["a"])
        inv_b = expand_wordnet_domain(case["id"] + "-b", case["domains"]["b"])
        for inv in (inv_a, inv_b):
            inv.terms = {term: row for term, row in inv.terms.items() if term not in excluded and all(part not in excluded for part in term.split())}
        result = find_bridges_from_inventories(inv_a, inv_b, max_results=50)
        rank = rank_polysemy(result, case["target"]) if case["type"] == "polysemy" else rank_soundalike(result, case.get("pun", ""), case["target"])
        rows.append({"id": case["id"], "type": case["type"], "target": case["target"], "rank": rank, "raw_bridge_count": result["raw_bridge_count"], "terms_a": len(inv_a.terms), "terms_b": len(inv_b.terms)})
    report = {
        "fixture": args.fixture,
        "metadata": fixture.get("metadata", ""),
        "overall": summarize(rows),
        "polysemy": summarize([r for r in rows if r["type"] == "polysemy"]),
        "soundalike": summarize([r for r in rows if r["type"] == "soundalike"]),
        "cases": rows,
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
