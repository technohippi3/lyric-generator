"""Rescore every fixture pair with live code and evaluate against labels.

Detection rule mirrors analyze_rhymes: a pair counts as a system-endorsed
rhyme when _rhyme_pair classifies it perfect/multisyllabic_perfect/slant at
strength >= 0.56 without trivial inflectional echo. Labels are yes/marginal/no
with perceptual-salience widths. Reports precision and recall under two
positive conventions (yes-only, yes+marginal), width agreement on labeled
rhymes, and per-stratum and per-split breakdowns. Unlabeled pairs are skipped,
so partial labeling never corrupts the metrics.

Usage: PYTHONPATH=src:. python benchmarks/rhyme_fixture_eval.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lyric_engine.analyzer import _line_report, _rhyme_pair, _shared_terminal_frame_length
from lyric_engine.pronunciation import PronunciationResolver

FIXTURE = Path("benchmarks/fixtures/rhyme_label_sample.json")
LABELS = Path("benchmarks/fixtures/rhyme_labels.json")
SPLIT = Path("benchmarks/fixtures/rhyme_label_split.json")
MIN_STRENGTH = 0.56
STRONG = {"perfect", "multisyllabic_perfect", "slant"}


def _end_candidates(text: str, index: int, resolver) -> list[dict]:
    """One-word and two-word line endings, extracted the way analyze_rhymes
    builds them, so eval scoring matches production rather than whichever
    span happened to be stored in the fixture."""
    line = _line_report(text, index, resolver)
    if not line["end_word"]:
        return []
    out = [{"line": index, "span": line["end_word"], "phrase": line["end_word"], "kind": "line_end"}]
    if len(line["words"]) >= 2:
        phrase = " ".join(line["words"][-2:])
        out.append({"line": index, "span": phrase, "phrase": phrase, "kind": "line_end_two_word"})
    return out


def rescore(pairs: list[dict], resolver) -> dict[str, dict]:
    out = {}
    for row in pairs:
        scope = row.get("scope", "end")
        pair = None
        if scope == "end" and row.get("text_a") and row.get("text_b"):
            if _shared_terminal_frame_length(row["text_a"], row["text_b"]) >= 2:
                # Production skips these line pairs entirely: shared terminal
                # frames are repetition, not rhyme.
                out[row["pair_id"]] = {"detected": False, "classification": "repetition", "strength": 0.0, "width": 0}
                continue
            candidates = []
            units_a = _end_candidates(row["text_a"], row.get("line_a", 0), resolver)
            units_b = _end_candidates(row["text_b"], row.get("line_b", 1), resolver)
            for ua in units_a:
                for ub in units_b:
                    if ua["kind"] != ub["kind"]:
                        continue
                    scored = _rhyme_pair(ua, ub, scope, resolver)
                    if scored:
                        candidates.append(scored)
            if candidates:
                pair = max(
                    candidates,
                    key=lambda c: (c["rhyme_strength"], len(c["a"]["span"].split()) + len(c["b"]["span"].split())),
                )
        else:
            a = {"line": row.get("line_a", 0), "span": row["span_a"], "phrase": row["span_a"], "kind": "eval"}
            b = {"line": row.get("line_b", 1), "span": row["span_b"], "phrase": row["span_b"], "kind": "eval"}
            pair = _rhyme_pair(a, b, scope, resolver)
        if pair is None:
            out[row["pair_id"]] = {"detected": False, "classification": "none", "strength": 0.0, "width": 0}
        else:
            detected = (
                pair["classification"] in STRONG
                and pair["rhyme_strength"] >= MIN_STRENGTH
                and not pair["trivial_inflectional_echo"]
            )
            out[row["pair_id"]] = {
                "detected": detected,
                "classification": pair["classification"],
                "strength": pair["rhyme_strength"],
                "width": pair["correspondence_width"],
                "echo": pair["morphological_echo"],
            }
    return out


def block(rows, positives):
    labeled = [r for r in rows if r["label"] in ("yes", "marginal", "no")]
    pos = [r for r in labeled if r["label"] in positives]
    detected = [r for r in labeled if r["system"]["detected"]]
    tp = [r for r in detected if r["label"] in positives]
    prec = len(tp) / len(detected) if detected else None
    rec = len(tp) / len(pos) if pos else None
    return {
        "n": len(labeled),
        "precision": round(prec, 3) if prec is not None else None,
        "recall": round(rec, 3) if rec is not None else None,
        "detected": len(detected),
        "positives": len(pos),
    }


def width_stats(rows):
    agree = over = under = 0
    errs = []
    for r in rows:
        if r["label"] in ("yes", "marginal") and r["label_width"] >= 1:
            diff = r["system"]["width"] - r["label_width"]
            errs.append(abs(diff))
            if diff == 0:
                agree += 1
            elif diff > 0:
                over += 1
            else:
                under += 1
    total = agree + over + under
    return {
        "n": total,
        "exact": agree,
        "system_wider": over,
        "system_narrower": under,
        "mean_abs_error": round(statistics.mean(errs), 3) if errs else None,
    }


def main() -> int:
    show_tune_failures_only = "--split" in sys.argv
    fixture = json.loads(FIXTURE.read_text())["pairs"]
    labels = json.loads(LABELS.read_text())["labels"] if LABELS.exists() else {}
    splits = json.loads(SPLIT.read_text()) if SPLIT.exists() else {}
    resolver = PronunciationResolver()
    scores = rescore(fixture, resolver)

    rows = []
    for pair in fixture:
        lab = labels.get(pair["pair_id"], {})
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "stratum": pair.get("stratum", "detected_end"),
                "split": splits.get(pair["pair_id"], "unassigned"),
                "label": lab.get("is_rhyme", "unlabeled"),
                "label_width": lab.get("width", 0),
                "system": scores[pair["pair_id"]],
                "spans": (pair["span_a"], pair["span_b"]),
            }
        )
    labeled = [r for r in rows if r["label"] != "unlabeled"]
    print(f"fixture pairs: {len(rows)}, labeled: {len(labeled)}")

    for convention, positives in (("yes-only", {"yes"}), ("yes+marginal", {"yes", "marginal"})):
        print(f"\n== positive convention: {convention} ==")
        print("overall:", block(labeled, positives))
        for stratum in sorted({r["stratum"] for r in labeled}):
            sub = [r for r in labeled if r["stratum"] == stratum]
            print(f"  {stratum}:", block(sub, positives))
        for split in ("tune", "holdout"):
            sub = [r for r in labeled if r["split"] == split]
            if sub:
                print(f"  split {split}:", block(sub, positives))

    print("\nwidth agreement on labeled rhymes:", width_stats(labeled))

    if show_tune_failures_only:
        failure_rows = [r for r in labeled if r["split"] != "holdout"]
        print("\nfailure lists restricted to the tune half (--split); holdout contributes aggregate numbers only")
    else:
        failure_rows = labeled
        print("\nWARNING: failure lists below include holdout pairs; reading them leaks. Use --split when tuning.")
    print("\nfalse positives (detected, label no):")
    for r in failure_rows:
        if r["system"]["detected"] and r["label"] == "no":
            print(" ", r["pair_id"], r["spans"][0], "//", r["spans"][1], r["system"]["classification"], round(r["system"]["strength"], 2))
    print("\nmissed rhymes (label yes, not detected):")
    for r in failure_rows:
        if r["label"] == "yes" and not r["system"]["detected"]:
            print(" ", r["pair_id"], r["spans"][0], "//", r["spans"][1], r["system"]["classification"], round(r["system"]["strength"], 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
