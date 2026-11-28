"""Fetch selected LRCLIB lyrics and run the song-analysis prototype.

Network input and lyrics cache stay outside version control. The JSON output keeps
metrics and short evidence spans, never full lyric text.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from lyric_engine.analyzer import analyze_song
from lyric_engine.pronunciation import PronunciationResolver

DEFAULT_QUERIES = [
    "2Pac Dear Mama",
    "2Pac Changes",
    "2Pac Brenda's Got a Baby",
    "2Pac I Get Around",
    "2Pac Trapped",
    "2Pac Keep Ya Head Up",
    "2Pac Hail Mary",
    "2Pac California Love",
    "2Pac Ambitionz Az a Ridah",
    "2Pac Life Goes On",
    "2Pac Hit Em Up",
    "2Pac Me Against the World",
    "2Pac So Many Tears",
    "2Pac Ghetto Gospel",
]


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def search(query: str) -> list[dict]:
    url = "https://lrclib.net/api/search?q=" + urllib.parse.quote(query)
    request = urllib.request.Request(url, headers={"User-Agent": "lyric-engine-corpus-probe/0.1"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.load(response)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def title_score(query: str, track: str) -> float:
    """Token-overlap score between the query's title portion and a track name.

    LRCLIB search results are ranked by the service, not by title fidelity, so
    the first artist match can be the wrong recording. This scores overlap
    between the query words after the artist token and the track name.
    """
    query_tokens = set(_norm(query).split()) - {"2pac", "tupac"}
    track_tokens = set(_norm(track).split())
    if not query_tokens:
        return 0.0
    return len(query_tokens & track_tokens) / len(query_tokens)


def pick_result(rows: list[dict], query: str = "") -> tuple[dict | None, float]:
    candidates = []
    for row in rows:
        artist = (row.get("artistName") or "").lower().replace("\x00", "").strip()
        lyrics = row.get("plainLyrics") or ""
        if ("2pac" in artist or "tupac" in artist) and len(lyrics) > 1200:
            candidates.append(row)
    if not candidates:
        return None, 0.0
    scored = [(title_score(query, row.get("trackName") or row.get("name") or ""), row) for row in candidates]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1], scored[0][0]


def compact_result(result: dict, lyrics_id: str) -> dict:
    return {
        "id": lyrics_id,
        "line_count": result["evidence"]["summary"]["line_count"],
        "coverage": result["coverage"],
        "dimensions": result["dimensions"],
        "top_findings": result["top_findings"][:8],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmarks/results/tupac-lrclib-analysis.json")
    parser.add_argument("--cache", default="/tmp/lyric-engine-lrclib-cache")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-g2p", action="store_true", help="disable neural G2P fallback for strict lexicon-only resolution")
    args = parser.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    resolver = PronunciationResolver(use_g2p=not args.no_g2p)
    rows = []
    failures = []
    queries = DEFAULT_QUERIES[: args.limit] if args.limit else DEFAULT_QUERIES
    for query in queries:
        key = slug(query)
        try:
            cached = cache / f"{key}.json"
            if cached.exists():
                selected = json.loads(cached.read_text())
                match_score = None
            else:
                selected, match_score = pick_result(search(query), query)
                if selected:
                    selected["_title_match_score"] = match_score
                cached.write_text(json.dumps(selected))
                time.sleep(0.25)
            if not selected:
                failures.append({"query": query, "error": "no_matching_lrclib_result"})
                continue
            lyrics = selected.get("plainLyrics") or ""
            analysis = analyze_song(lyrics, resolver=resolver)
            rows.append(compact_result(analysis, key))
            rows[-1]["track"] = selected.get("trackName") or selected.get("name") or query
            rows[-1]["artist"] = selected.get("artistName") or ""
            rows[-1]["lrclib_id"] = selected.get("id")
            score = selected.get("_title_match_score")
            if score is None:
                score = title_score(query, selected.get("trackName") or selected.get("name") or "")
            if score is not None:
                rows[-1]["title_match_score"] = score
                if score < 0.5:
                    rows[-1]["title_warning"] = "weak_title_match_verify_recording"
        except Exception as exc:
            failures.append({"query": query, "error": type(exc).__name__ + ": " + str(exc)[:160]})

    dimensions = {}
    if rows:
        for name in rows[0]["dimensions"]:
            values = [row["dimensions"][name]["raw"] for row in rows if isinstance(row["dimensions"][name]["raw"], (int, float))]
            if values:
                dimensions[name] = {"mean": sum(values) / len(values), "min": min(values), "max": max(values), "n": len(values)}
    report = {"source": "lrclib", "artist_query": "2Pac/Tupac", "songs_analyzed": len(rows), "failures": failures, "aggregate_dimensions": dimensions, "songs": rows}
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "songs"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
