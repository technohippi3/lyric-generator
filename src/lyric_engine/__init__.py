"""Lyrical intelligence engine: phonetic kernel and retrieval primitives."""

from .api import compare_sounds, pronounce
from .pronunciation import PronunciationResolver, Pronunciation, PronunciationResult
from .alignment import compare_pronunciations
from .rhyme import compare_rhyme, find_rhymes
from .oronyms import find_soundalikes
from .analyzer import analyze_rhymes

__all__ = [
    "pronounce",
    "compare_sounds",
    "PronunciationResolver",
    "Pronunciation",
    "PronunciationResult",
    "compare_pronunciations",
    "compare_rhyme",
    "find_rhymes",
    "find_soundalikes",
    "analyze_rhymes",
]
