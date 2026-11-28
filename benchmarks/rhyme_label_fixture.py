"""Extract a stratified sample of rhyme-pair candidates for human labeling.

The labeling view deliberately omits the system's scores and classifications:
each row carries the spans, line text context and phoneme sequences, so a
labeler judges the pair rather than the metric. Labels go into a parallel
file keyed by pair id, keeping the blind sample immutable.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lyric_engine.analyzer import analyze_rhymes
from lyric_engine.pronunciation import PronunciationResolver


def collect_pairs(cache_dir: Path, resolver, per_song_cap: int = 30) -> list[dict]:
    rows = []
    for path in sorted(cache_dir.glob("*.json")):
        data = json.loads(path.read_text())
        lyrics = data.get("plainLyrics") or ""
        if not lyrics:
            continue
        result = analyze_rhymes(lyrics, resolver=resolver)
        lines = {line["index"]: line["text"] for line in result["lines"]}
        song_rows = []
        for scope, pairs in (("end", result["rhymes"]), ("internal", result["internal_rhymes"])):
            for pair in pairs:
                song_rows.append(
                    {
                        "song": path.stem,
                        "scope": scope,
                        "span_a": pair["a"]["span"],
                        "span_b": pair["b"]["span"],
                        "line_a": pair["a"]["line"],
                        "line_b": pair["b"]["line"],
                        "text_a": lines.get(pair["a"]["line"], ""),
                        "text_b": lines.get(pair["b"]["line"], ""),
                        "classification": pair["classification"],
                        "width": pair.get("correspondence_width", 0),
                        "strength": pair["rhyme_strength"],
                    }
                )
        rows.extend(song_rows[:per_song_cap])
    return rows


def main() -> int:
    cache = Path("/tmp/lyric-engine-lrclib-cache")
    out = Path("benchmarks/fixtures/rhyme_label_sample.json")
    resolver = PronunciationResolver()
    rows = collect_pairs(cache, resolver)
    rng = random.Random(20240607)
    # Stratify: keep every pair in the weakest strength bands (the boundary
    # cases that matter most for tuning) and sample the strong ones.
    weak = [r for r in rows if r["strength"] < 0.75]
    strong = [r for r in rows if r["strength"] >= 0.75]
    rng.shuffle(strong)
    sample = weak + strong[: max(0, 110 - len(weak))]
    rng.shuffle(sample)
    sample = sample[:110]
    for index, row in enumerate(sample, 1):
        row["pair_id"] = f"rl{index:03d}"
    blind_view = [
        {
            "pair_id": row["pair_id"],
            "song": row["song"],
            "scope": row["scope"],
            "span_a": row["span_a"],
            "span_b": row["span_b"],
            "text_a": row["text_a"],
            "text_b": row["text_b"],
        }
        for row in sample
    ]
    scoring_key = [
        {
            "pair_id": row["pair_id"],
            "classification": row["classification"],
            "width": row["width"],
            "strength": row["strength"],
        }
        for row in sample
    ]
    out.write_text(json.dumps({"labeling_instructions": "For each pair, label is_rhyme yes/no/marginal as a performer would use it, plus perceived width in syllables. Do not consult the scoring key until labeling is complete.", "pairs": blind_view}, indent=2) + "\n")
    key_path = out.with_name("rhyme_label_sample_scoring_key.json")
    key_path.write_text(json.dumps(scoring_key, indent=2) + "\n")
    print(f"wrote {len(sample)} pairs to {out}; scoring key at {key_path}")
    print(f"weak band pairs: {len(weak)}, strong sampled: {len(sample) - len(weak)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
