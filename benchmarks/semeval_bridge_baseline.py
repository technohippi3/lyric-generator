"""Seeded SemEval pun bridge recall baseline.

The archive is external evaluation input and is not vendored. Domain inventories
are derived automatically from the two gold senses; target forms are removed.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path

from nltk.corpus import wordnet as wn

from lyric_engine.semantic import DomainInventory, find_bridges_from_inventories
from lyric_engine.pronunciation import normalize_word
from lyric_engine.lexicon import PronunciationLexicon
from lyric_engine.phoneme import strip_stress

STOP = set("a an the of to in on for with and or be is are was were by at from as that this it".split())


def parse_words(path: Path) -> dict[str, str]:
    root = ET.parse(path).getroot()
    return {word.attrib["id"]: word.text or "" for word in root.iter("word")}


def exclusions(*forms: str) -> set[str]:
    out = set()
    for form in forms:
        base = normalize_word(form)
        if not base:
            continue
        out.add(base)
        for pos in (wn.NOUN, wn.VERB, wn.ADJ, wn.ADV):
            morph = wn.morphy(base, pos)
            if morph:
                out.add(morph)
    return out


def inventory_from_sense(name: str, sense_key: str, excluded: set[str], max_terms: int = 100) -> DomainInventory:
    inv = DomainInventory(name)
    try:
        seed = wn.synset_from_sense_key(sense_key)
    except Exception:
        return inv

    def allowed(lemma: str) -> bool:
        norm = normalize_word(lemma.replace("_", " "))
        return bool(norm) and norm not in excluded and all(part not in excluded for part in norm.split())

    def add_synset(synset, score: float, relation: str):
        for lemma in synset.lemma_names():
            if allowed(lemma):
                inv.add(lemma, score, relation, [synset.name()])
        add_gloss(synset, score, [synset.name()])

    def add_gloss(synset, score: float, provenance: list[str]):
        for token in re.findall(r"[A-Za-z]+", synset.definition().lower()):
            morph = wn.morphy(token) or token
            if token not in STOP and len(token) > 2 and allowed(morph):
                inv.add(morph, score * 0.55, "gloss", provenance)

    # Do not use the gold synset itself as a seed. The domain representation is
    # its gloss and neighbourhood; otherwise semantic scoring can recover the
    # answer by circular use of the annotation being simulated.
    add_gloss(seed, 1.0, [])
    related = []
    for rel, score in ((seed.hypernyms(), 0.72), (seed.hyponyms()[:10], 0.68), (seed.also_sees(), 0.62), (seed.similar_tos(), 0.62)):
        for synset in rel:
            related.append((synset, score))
    for synset, score in related[:30]:
        add_synset(synset, score, "wordnet-neighbour")
        for child in synset.hyponyms()[:6]:
            add_synset(child, score * 0.72, "second-hop-hyponym")
    inv.terms = dict(sorted(inv.terms.items(), key=lambda item: item[1]["score"], reverse=True)[:max_terms])
    return inv


def rank_polysemy(result: dict, target: str) -> int | None:
    target = normalize_word(target)
    for index, item in enumerate(result["results"], 1):
        if item["type"] == "polysemy" and normalize_word(item["bridge"]) == target:
            return index
    return None


def rank_soundalike(result: dict, left: str, right: str) -> int | None:
    wanted = {normalize_word(left), normalize_word(right)}
    for index, item in enumerate(result["results"], 1):
        if item["type"] not in {"homophone", "near-homophone"}:
            continue
        got = {normalize_word(item.get("left_anchor", "")), normalize_word(item.get("right_anchor", ""))}
        if got == wanted:
            return index
    return None


def summarize(rows: list[dict], key: str = "rank") -> dict:
    for k in (10, 20, 50):
        pass
    return {
        "cases": len(rows),
        "recall_at_10": sum(1 for r in rows if r[key] and r[key] <= 10) / len(rows) if rows else 0,
        "recall_at_20": sum(1 for r in rows if r[key] and r[key] <= 20) / len(rows) if rows else 0,
        "recall_at_50": sum(1 for r in rows if r[key] and r[key] <= 50) / len(rows) if rows else 0,
        "mrr": statistics.mean(1 / r[key] if r[key] else 0 for r in rows) if rows else 0,
        "mean_inventory_terms": statistics.mean((r["terms_a"] + r["terms_b"]) / 2 for r in rows) if rows else 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive_root", nargs="?", default="/tmp/pun-data/semeval2017_task7")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", default="benchmarks/results/semeval-bridge-baseline.json")
    args = parser.parse_args()
    root = Path(args.archive_root) / "data" / "test"
    rows = []
    lexicon = PronunciationLexicon.default()

    # Homographic cases: two senses of one target form.
    words = parse_words(root / "subtask3-homographic-test.xml")
    for line_no, line in enumerate((root / "subtask3-homographic-test.gold").read_text().splitlines()):
        if args.limit and line_no >= args.limit:
            break
        token_id, sense_a, sense_b = line.split()[:3]
        target = words[token_id]
        excluded = exclusions(target)
        inv_a = inventory_from_sense("sense-a", sense_a, excluded)
        inv_b = inventory_from_sense("sense-b", sense_b, excluded)
        result = find_bridges_from_inventories(inv_a, inv_b, max_results=50)
        rows.append({"kind": "homographic", "id": token_id, "target": target, "rank": rank_polysemy(result, target), "raw_bridge_count": result["raw_bridge_count"], "terms_a": len(inv_a.terms), "terms_b": len(inv_b.terms)})

    # Heterographic cases: pun form and distinct target form.
    words = parse_words(root / "subtask3-heterographic-test.xml")
    for line_no, line in enumerate((root / "subtask3-heterographic-test.gold").read_text().splitlines()):
        if args.limit and line_no >= args.limit:
            break
        token_id, sense_a, sense_b = line.split()[:3]
        pun = words[token_id]
        target = sense_b.split(";")[0].split("%")[0].replace("_", " ")
        excluded = exclusions(pun, target)
        inv_a = inventory_from_sense("pun-sense", sense_a, excluded)
        target_sense = sense_b.split(";")[0]
        inv_b = inventory_from_sense("target-sense", target_sense, excluded)
        if not inv_b.terms:
            for alternate in sense_b.split(";")[1:]:
                trial = inventory_from_sense("target-sense", alternate, excluded)
                if trial.terms:
                    target_sense = alternate
                    inv_b = trial
                    break
        result = find_bridges_from_inventories(inv_a, inv_b, max_results=50)
        pun_entries = lexicon.entries.get(normalize_word(pun), [])
        target_entries = lexicon.entries.get(normalize_word(target), [])
        exact_same_pronunciation = bool(pun_entries and target_entries and strip_stress(pun_entries[0].phonemes) == strip_stress(target_entries[0].phonemes))
        pun_in_cmudict = any(entry.provenance == "cmudict" for entry in pun_entries)
        target_in_cmudict = any(entry.provenance == "cmudict" for entry in target_entries)
        rows.append({"kind": "heterographic", "id": token_id, "target": f"{pun} / {target}", "rank": rank_soundalike(result, pun, target), "raw_bridge_count": result["raw_bridge_count"], "terms_a": len(inv_a.terms), "terms_b": len(inv_b.terms), "pun_pronounceable": bool(pun_entries), "target_pronounceable": bool(target_entries), "pun_in_cmudict": pun_in_cmudict, "target_in_cmudict": target_in_cmudict, "exact_cmudict_homophone": exact_same_pronunciation})

    report = {
        "limit_per_type": args.limit,
        "overall": summarize(rows),
        "homographic": summarize([r for r in rows if r["kind"] == "homographic"]),
        "heterographic": summarize([r for r in rows if r["kind"] == "heterographic"]),
        "heterographic_coverage": {
            "pun_pronounceable": sum(1 for r in rows if r["kind"] == "heterographic" and r.get("pun_pronounceable")),
            "target_pronounceable": sum(1 for r in rows if r["kind"] == "heterographic" and r.get("target_pronounceable")),
            "pun_in_cmudict": sum(1 for r in rows if r["kind"] == "heterographic" and r.get("pun_in_cmudict")),
            "target_in_cmudict": sum(1 for r in rows if r["kind"] == "heterographic" and r.get("target_in_cmudict")),
            "exact_cmudict_homophone": sum(1 for r in rows if r["kind"] == "heterographic" and r.get("exact_cmudict_homophone")),
        },
        "cases": rows,
    }
    payload = json.dumps(report, indent=2)
    Path(args.output).write_text(payload + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
