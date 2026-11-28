"""Direct CMUdict ingestion and pronunciation-lexicon indices."""

from __future__ import annotations

import re
from dataclasses import dataclass
from importlib import resources
from functools import lru_cache
from pathlib import Path

from .phoneme import strip_stress

_VARIANT_RE = re.compile(r"^(?P<word>.+)\((?P<variant>\d+)\)$")


@dataclass(frozen=True)
class LexiconEntry:
    word: str
    phonemes: tuple[str, ...]
    variant: int = 1
    provenance: str = "cmudict"
    comment: str | None = None

    @property
    def stress_stripped(self) -> tuple[str, ...]:
        return strip_stress(self.phonemes)


class PronunciationLexicon:
    """In-memory CMU pronunciation lexicon."""

    def __init__(self, entries: dict[str, list[LexiconEntry]]):
        self.entries = entries
        self._exact: dict[tuple[str, ...], list[LexiconEntry]] = {}
        for forms in entries.values():
            for entry in forms:
                self._exact.setdefault(entry.stress_stripped, []).append(entry)

    @classmethod
    def from_text(cls, text: str, provenance: str = "cmudict") -> "PronunciationLexicon":
        entries: dict[str, list[LexiconEntry]] = {}
        for line_number, raw in enumerate(text.splitlines(), 1):
            line = raw.strip()
            if not line or line.startswith(";;;"):
                continue
            comment = None
            if "#" in line:
                line, comment = line.split("#", 1)
                line = line.rstrip()
                comment = comment.strip() or None
            parts = line.split()
            if len(parts) < 2:
                continue
            key, phones = parts[0], tuple(parts[1:])
            match = _VARIANT_RE.match(key)
            if match:
                word = match.group("word")
                variant = int(match.group("variant"))
            else:
                word = key
                variant = 1
            normalized = word.lower()
            entries.setdefault(normalized, []).append(
                LexiconEntry(
                    word=normalized,
                    phonemes=phones,
                    variant=variant,
                    provenance=provenance,
                    comment=comment,
                )
            )
        return cls(entries)

    @classmethod
    def from_file(cls, path: str | Path) -> "PronunciationLexicon":
        return cls.from_text(Path(path).read_text(encoding="utf-8"), provenance=str(path))

    @classmethod
    @lru_cache(maxsize=1)
    def default(cls) -> "PronunciationLexicon":
        data = resources.files("lyric_engine.data").joinpath("cmudict.dict").read_text(encoding="utf-8")
        return cls.from_text(data)


    def add_entry(self, entry: LexiconEntry):
        """Add one pronunciation entry and update the exact-pronunciation index."""
        forms = self.entries.setdefault(entry.word.lower(), [])
        forms.append(entry)
        self._exact.setdefault(entry.stress_stripped, []).append(entry)

    def lookup(self, word: str) -> list[LexiconEntry]:
        return list(self.entries.get(word.lower(), []))

    def exact_pronunciation_matches(self, phonemes: tuple[str, ...]) -> list[LexiconEntry]:
        """Entries whose stress-stripped phoneme sequence exactly equals the query."""
        return list(self._exact.get(strip_stress(phonemes), []))

    def all_entries(self) -> list[LexiconEntry]:
        return [entry for forms in self.entries.values() for entry in forms]

    def __len__(self) -> int:
        return len(self.entries)
