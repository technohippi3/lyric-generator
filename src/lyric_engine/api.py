"""Text-level public API wrappers for the phonetic kernel."""

from __future__ import annotations

from .alignment import compare_pronunciations
from .pronunciation import PronunciationResolver, ResolutionOptions
from .rhyme import joined_pronunciation


def pronounce(text: str, options: dict | None = None, overrides: dict[str, str | list[str]] | None = None) -> dict:
    resolver = PronunciationResolver(overrides=overrides)
    resolution_options = ResolutionOptions(**(options or {}))
    result = resolver.pronounce(text, resolution_options)
    return {
        "text": text,
        "tokens": [
            {
                "text": token.text,
                "normalized": token.normalized,
                "start": token.start,
                "end": token.end,
                "known": token.known,
                "hypotheses": [
                    {
                        "phonemes": list(hyp.phonemes),
                        "provenance": hyp.provenance,
                        "source_word": hyp.source_word,
                        "variant": hyp.variant,
                        "transformations": list(hyp.transformations),
                        "syllables": [list(syllable) for syllable in hyp.syllables],
                        "syllable_count": hyp.syllable_count,
                        "stress_pattern": list(hyp.stress_pattern),
                    }
                    for hyp in token.hypotheses
                ],
            }
            for token in result.tokens
        ],
        "unknown_words": list(result.unknown_words),
    }


def _first_joined(text: str, resolver: PronunciationResolver) -> tuple[str, ...]:
    streams = resolver.phrase_streams(text, max_streams=1)
    if not streams:
        return ()
    return joined_pronunciation(streams[0]).phonemes


def compare_sounds(a: str, b: str) -> dict:
    """General phonetic similarity for words or short phrases."""
    resolver = PronunciationResolver()
    pa, pb = _first_joined(a, resolver), _first_joined(b, resolver)
    result = compare_pronunciations(pa, pb)
    result.update({"a": a, "b": b, "unresolved_a": list(resolver.pronounce(a).unknown_words), "unresolved_b": list(resolver.pronounce(b).unknown_words)})
    return result
