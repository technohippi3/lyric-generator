"""Build and extend the stratified rhyme-pair labeling fixture.

Strata:
- detected_end: pairs the system emits as end rhymes. The first 110 rows
  predate this rewrite and oversample strong pairs in long songs; that bias
  is documented rather than hidden because their labels already exist.
- rejected_end: line-end pairs inside the 8-line comparison window that the
  system does NOT emit as perfect/slant. These make recall measurable: any
  of them a labeler judges a rhyme is a rhyme the system missed.
- internal: within-line word pairs the system emits as internal rhymes.

The stored rows carry spans and context but no system scores. Labels live in
rhyme_labels.json. The eval script (rhyme_fixture_eval.py) rescores every
stored pair with live code, so the fixture never goes stale.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lyric_engine.analyzer import analyze_rhymes
from lyric_engine.pronunciation import PronunciationResolver

WINDOW = 8
FIXTURE = Path("benchmarks/fixtures/rhyme_label_sample.json")


def _active_lines(result: dict) -> list[dict]:
    seen = set()
    out = []
    for line in result["lines"]:
        key = " ".join(line["text"].lower().split())
        if key in seen or not key:
            continue
        seen.add(key)
        out.append(line)
    return out


def _end_span(line: dict) -> str:
    words = line["text"].split()
    return " ".join(words[-2:]) if len(words) >= 2 else line["text"].strip()


def collect_song_material(cache_dir: Path, resolver) -> dict[str, dict]:
    songs = {}
    for path in sorted(cache_dir.glob("*.json")):
        data = json.loads(path.read_text())
        lyrics = data.get("plainLyrics") or ""
        if not lyrics:
            continue
        result = analyze_rhymes(lyrics, resolver=resolver)
        lines = {line["index"]: line["text"] for line in result["lines"]}
        active = _active_lines(result)
        strong_end_keys = set()
        detected_end = []
        for pair in result["rhymes"]:
            key = tuple(sorted((pair["a"]["line"], pair["b"]["line"])))
            row = {
                "song": path.stem,
                "scope": "end",
                "span_a": pair["a"]["span"],
                "span_b": pair["b"]["span"],
                "line_a": pair["a"]["line"],
                "line_b": pair["b"]["line"],
                "text_a": lines.get(pair["a"]["line"], ""),
                "text_b": lines.get(pair["b"]["line"], ""),
            }
            detected_end.append((key, pair["classification"], row))
            if pair["classification"] in {"perfect", "multisyllabic_perfect", "slant"}:
                strong_end_keys.add(key)
        internal = []
        for pair in result["internal_rhymes"]:
            internal.append(
                {
                    "song": path.stem,
                    "scope": "internal",
                    "span_a": pair["a"]["span"],
                    "span_b": pair["b"]["span"],
                    "line_a": pair["a"]["line"],
                    "line_b": pair["b"]["line"],
                    "text_a": lines.get(pair["a"]["line"], ""),
                    "text_b": lines.get(pair["b"]["line"], ""),
                }
            )
        # Rejected candidates: active lines with resolvable end words, paired
        # inside the window, that the system did not emit as a strong rhyme.
        rejected = []
        for i, la in enumerate(active):
            if not la["end_word"]:
                continue
            for lb in active[i + 1 :]:
                if not lb["end_word"] or abs(la["index"] - lb["index"]) > WINDOW:
                    continue
                key = tuple(sorted((la["index"], lb["index"])))
                if key in strong_end_keys:
                    continue
                rejected.append(
                    {
                        "song": path.stem,
                        "scope": "end",
                        "span_a": _end_span(la),
                        "span_b": _end_span(lb),
                        "line_a": la["index"],
                        "line_b": lb["index"],
                        "text_a": la["text"],
                        "text_b": lb["text"],
                        "rejected_assonance_only": key in {k for k, cls, _ in detected_end},
                    }
                )
        songs[path.stem] = {"detected_end": detected_end, "internal": internal, "rejected": rejected}
    return songs


def main() -> int:
    cache = Path("/tmp/lyric-engine-lrclib-cache")
    resolver = PronunciationResolver()
    rng = random.Random(20240607)
    songs = collect_song_material(cache, resolver)

    existing = json.loads(FIXTURE.read_text())["pairs"]
    existing_keys = {(row["song"], row["span_a"], row["span_b"]) for row in existing}

    # Negatives: 40 rejected end pairs, allocated proportionally across songs.
    all_rejected = [row for song in songs.values() for row in song["rejected"] if (row["song"], row["span_a"], row["span_b"]) not in existing_keys]
    rng.shuffle(all_rejected)
    negatives = all_rejected[:40]

    # Internal: 25 emitted internal pairs spread across songs.
    all_internal = [row for song in songs.values() for row in song["internal"] if (row["song"], row["span_a"], row["span_b"]) not in existing_keys]
    rng.shuffle(all_internal)
    internals = all_internal[:25]

    new_rows = negatives + internals
    start = len(existing) + 1
    blind_new = []
    for offset, row in enumerate(new_rows):
        pid = f"rl{start + offset:03d}"
        row_out = {
            "pair_id": pid,
            "song": row["song"],
            "scope": row["scope"],
            "span_a": row["span_a"],
            "span_b": row["span_b"],
            "line_a": row["line_a"],
            "line_b": row["line_b"],
            "text_a": row["text_a"],
            "text_b": row["text_b"],
        }
        blind_new.append(row_out)

    # Stratum tags for existing rows: they are all detected-end.
    for row in existing:
        row["stratum"] = "detected_end"
    for row in blind_new[: len(negatives)]:
        row["stratum"] = "rejected_end"
    for row in blind_new[len(negatives) :]:
        row["stratum"] = "internal"

    fixture = {
        "labeling_instructions": (
            "For each pair, judge whether a performer could use it as an end or internal rhyme: "
            "yes / marginal / no. Width is the count of syllables whose correspondence is "
            "perceptually salient to a listener, not merely phonetically present. Do not consult "
            "system output while labeling."
        ),
        "pairs": existing + blind_new,
    }
    FIXTURE.write_text(json.dumps(fixture, indent=2) + "\n")
    print(f"fixture now {len(fixture['pairs'])} pairs: {len(existing)} existing, {len(negatives)} negatives, {len(internals)} internal")
    for row in blind_new:
        print(row["pair_id"], row["stratum"], "|", row["span_a"], "//", row["span_b"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
