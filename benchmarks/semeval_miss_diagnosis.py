"""Diagnose SemEval homographic misses and compare trivial frequency baselines."""

from __future__ import annotations

import argparse
import json
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

from nltk.corpus import wordnet as wn
from wordfreq import zipf_frequency

from benchmarks.semeval_bridge_baseline import exclusions, inventory_from_sense
from lyric_engine.lexicon import PronunciationLexicon
from lyric_engine.pronunciation import normalize_word
from lyric_engine.semantic import _domain_synset_scores, _polysemy_candidate_index


def parse_words(path: Path):
    root = ET.parse(path).getroot()
    return {word.attrib["id"]: word.text or "" for word in root.iter("word")}


def frequency_baseline(rows: list[tuple[str, int]], targets: list[str]) -> dict:
    rows = sorted(rows, reverse=True)
    positions = {word: index + 1 for index, (_score, word) in enumerate(rows)}
    ranks = [positions.get(target) for target in targets]
    return {
        "candidates": len(rows),
        "recall_at_10": sum(1 for rank in ranks if rank and rank <= 10) / len(ranks),
        "recall_at_20": sum(1 for rank in ranks if rank and rank <= 20) / len(ranks),
        "recall_at_50": sum(1 for rank in ranks if rank and rank <= 50) / len(ranks),
        "mrr": statistics.mean(1 / rank if rank else 0 for rank in ranks),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="benchmarks/results/semeval-bridge-near-100.json")
    parser.add_argument("--output", default="benchmarks/results/semeval-homographic-miss-diagnosis.json")
    args = parser.parse_args()
    result_path = Path(args.results)
    results = json.loads(result_path.read_text())
    root = Path("/tmp/pun-data/semeval2017_task7/data/test")
    words = parse_words(root / "subtask3-homographic-test.xml")
    gold_lines = (root / "subtask3-homographic-test.gold").read_text().splitlines()[:100]
    lexicon = PronunciationLexicon.default()
    index_rows = _polysemy_candidate_index(lexicon)
    by_word = {word: (sense_count, closure) for word, sense_count, closure in index_rows}

    target_rows = []
    frequency_rows = []
    sense_rows = []
    for word, sense_count, _closure in index_rows:
        if sense_count >= 2:
            frequency_rows.append((zipf_frequency(word, "en"), word))
            sense_rows.append((sense_count, word))

    for line, result_row in zip(gold_lines, [r for r in results["cases"] if r["kind"] == "homographic"]):
        token_id, sense_a, sense_b = line.split()[:3]
        target = normalize_word(words[token_id])
        excluded = exclusions(target)
        inv_a = inventory_from_sense("sense-a", sense_a, excluded)
        inv_b = inventory_from_sense("sense-b", sense_b, excluded)
        domain_a = _domain_synset_scores(inv_a)
        domain_b = _domain_synset_scores(inv_b)
        entry = by_word.get(target)
        if entry is None:
            diagnosis = "absent-from-pronunciation-index"
            sem_a = sem_b = support = support_rank = final_rank = 0
        else:
            sense_count, closure = entry
            sem_a = inv_a.terms.get(target, {}).get("score", 0.0)
            sem_b = inv_b.terms.get(target, {}).get("score", 0.0)
            for ancestor, depth in closure.items():
                sem_a = max(sem_a, domain_a.get(ancestor, 0.0) * (0.82 ** depth))
                sem_b = max(sem_b, domain_b.get(ancestor, 0.0) * (0.82 ** depth))
            support = min(sem_a, sem_b)
            support_rank = None
            final_rank = None
            if not result_row["rank"] and support >= 0.12:
                better_support = 0
                better_final = 0
                target_final = 0.42 * (sem_a + sem_b) + 0.16
                for word, other_sense_count, other_closure in index_rows:
                    if other_sense_count < 2:
                        continue
                    other_a = inv_a.terms.get(word, {}).get("score", 0.0)
                    other_b = inv_b.terms.get(word, {}).get("score", 0.0)
                    for ancestor, depth in other_closure.items():
                        other_a = max(other_a, domain_a.get(ancestor, 0.0) * (0.82 ** depth))
                        other_b = max(other_b, domain_b.get(ancestor, 0.0) * (0.82 ** depth))
                    better_support += int(min(other_a, other_b) > support)
                    better_final += int(0.42 * (other_a + other_b) + 0.16 > target_final)
                support_rank = better_support + 1
                final_rank = better_final + 1
            if sense_count < 2:
                diagnosis = "not-polysemous-in-wordnet"
            elif support < 0.12:
                diagnosis = "anchoring-below-threshold"
            elif support_rank is not None and support_rank > 300:
                diagnosis = "beyond-global-candidate-truncation"
            elif result_row["rank"]:
                diagnosis = "hit"
            else:
                diagnosis = "ranking-or-final-order-failure"
        target_rows.append({
            "target": target,
            "engine_rank": result_row["rank"],
            "semantic_a": round(sem_a, 6) if entry else 0,
            "semantic_b": round(sem_b, 6) if entry else 0,
            "support": round(support, 6) if entry else 0,
            "support_rank_unfiltered": support_rank,
            "final_rank_unfiltered": final_rank,
            "diagnosis": diagnosis,
        })

    targets = [row["target"] for row in target_rows]
    report = {
        "diagnosis_counts": {name: sum(1 for row in target_rows if row["diagnosis"] == name) for name in sorted({row["diagnosis"] for row in target_rows})},
        "misses": [row for row in target_rows if not row["engine_rank"]],
        "frequency_baseline": frequency_baseline(frequency_rows, targets),
        "polysemy_count_baseline": frequency_baseline(sense_rows, targets),
        "cases": target_rows,
    }
    output = Path(args.output)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in {"cases", "misses"}}, indent=2))
    print("miss diagnoses", report["diagnosis_counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
