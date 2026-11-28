"""Command-line interface returning structured JSON."""

from __future__ import annotations

import argparse
import json
import sys

from .analyzer import analyze_rhymes, analyze_song
from .api import compare_sounds, pronounce
from .oronyms import OronymSearcher
from .pronunciation import PronunciationResolver
from .rhyme import compare_rhyme, default_rhyme_index
from .semantic import find_domain_bridges


def emit(data: dict, pretty: bool = False) -> None:
    print(json.dumps(data, indent=2 if pretty else None, sort_keys=pretty))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lyric-engine")
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pronounce")
    p.add_argument("text")

    p = sub.add_parser("compare-sounds")
    p.add_argument("a")
    p.add_argument("b")

    p = sub.add_parser("compare-rhyme")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--anchor", choices=["auto", "last_stressed", "first_stressed", "last_vowel"], default="auto", help="auto (default) reports the stronger of first/last-stressed alignments, which suits interactive comparison but overestimates; use last_stressed for the conservative measurement used in song analysis")

    p = sub.add_parser("find-rhymes")
    p.add_argument("target")
    p.add_argument("--max-results", type=int, default=25)
    p.add_argument("--syllables", type=int)
    p.add_argument("--min-strength", type=float, default=0.58)
    p.add_argument("--no-slant", action="store_true")
    p.add_argument("--stress-pattern", help="vowel stress pattern such as 10")
    p.add_argument("--min-commonness", type=float, help="0..1 minimum using the bootstrap frequency table")
    p.add_argument("--anchor", choices=["auto", "last_stressed", "first_stressed", "last_vowel"], default="last_stressed", help="scoring anchor; last_stressed (default) matches index construction")

    p = sub.add_parser("soundalikes")
    p.add_argument("target")
    p.add_argument("--mode", choices=["exact", "connected-speech", "both"], default="both")
    p.add_argument("--max-results", type=int, default=20)
    p.add_argument("--max-transformations", type=int, default=1)
    p.add_argument("--include-input", action="store_true")

    p = sub.add_parser("find-bridges")
    p.add_argument("domain_a")
    p.add_argument("domain_b")
    p.add_argument("--max-results", type=int, default=50)
    p.add_argument("--max-terms", type=int, default=250)
    p.add_argument("--include-resegmentation", action="store_true")

    p = sub.add_parser("analyze-rhymes")
    p.add_argument("path", nargs="?", help="lyrics file; stdin when omitted")

    p = sub.add_parser("analyze-song")
    p.add_argument("path", nargs="?", help="lyrics file; stdin when omitted")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "pronounce":
        data = pronounce(args.text)
    elif args.command == "compare-sounds":
        data = compare_sounds(args.a, args.b)
    elif args.command == "compare-rhyme":
        data = compare_rhyme(args.a, args.b, anchor=args.anchor)
    elif args.command == "find-rhymes":
        constraints = {
            "max_results": args.max_results,
            "include_slant": not args.no_slant,
            "min_strength": args.min_strength,
        }
        if args.syllables is not None:
            constraints["syllables"] = args.syllables
        if args.stress_pattern:
            constraints["stress_pattern"] = args.stress_pattern
        if args.min_commonness is not None:
            from .fluency import FrequencyTable
            constraints["frequency_table"] = FrequencyTable()
            constraints["min_commonness"] = args.min_commonness
        constraints["anchor"] = args.anchor
        data = default_rhyme_index().search(args.target, **constraints)
    elif args.command == "soundalikes":
        searcher = OronymSearcher()
        data = searcher.search(
            args.target,
            mode=args.mode,
            max_results=args.max_results,
            max_transformations=args.max_transformations,
            include_input=args.include_input,
        )
    elif args.command == "find-bridges":
        data = find_domain_bridges(args.domain_a.split(","), args.domain_b.split(","), max_terms_per_domain=args.max_terms, include_resegmentation=args.include_resegmentation, max_results=args.max_results)
    elif args.command == "analyze-rhymes":
        text = open(args.path, encoding="utf-8").read() if args.path else sys.stdin.read()
        data = analyze_rhymes(text)
    elif args.command == "analyze-song":
        text = open(args.path, encoding="utf-8").read() if args.path else sys.stdin.read()
        data = analyze_song(text)
    else:
        raise AssertionError(args.command)
    emit(data, args.pretty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
