"""Text normalization, pronunciation hypotheses and approximate syllabification."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from .lexicon import LexiconEntry, PronunciationLexicon
from .phoneme import is_vowel, stress_of, strip_stress

TOKEN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+(?:['’\-][A-Za-zÀ-ÖØ-öø-ÿ0-9]+)*")

# A conservative English onset inventory used only for inferred syllable
# boundaries. Boundary inference is exposed as approximate rather than treated
# as dictionary truth.
LEGAL_ONSETS = frozenset(
    """
P B T D K G F V TH DH S Z SH HH CH JH M N L R W Y
PL BL KL GL FL SL PR BR TR DR KR GR FR THR SHR
SP ST SK SM SN SW TW DW GW KW
SPL SPR STR SKR SKW
""".split()
)


@dataclass(frozen=True)
class Pronunciation:
    phonemes: tuple[str, ...]
    provenance: str
    source_word: str | None = None
    variant: int = 1
    transformations: tuple[str, ...] = ()

    @property
    def stress_stripped(self) -> tuple[str, ...]:
        return strip_stress(self.phonemes)

    @property
    def nuclei_indices(self) -> tuple[int, ...]:
        return tuple(i for i, phoneme in enumerate(self.phonemes) if is_vowel(phoneme))

    @property
    def syllable_count(self) -> int:
        return len(self.nuclei_indices)

    @property
    def stress_pattern(self) -> tuple[int, ...]:
        return tuple(stress_of(self.phonemes[i]) or 0 for i in self.nuclei_indices)

    @property
    def syllables(self) -> tuple[tuple[str, ...], ...]:
        return syllabify(self.phonemes)


@dataclass(frozen=True)
class TokenPronunciations:
    text: str
    normalized: str
    start: int
    end: int
    hypotheses: tuple[Pronunciation, ...] = ()

    @property
    def known(self) -> bool:
        return bool(self.hypotheses)


@dataclass(frozen=True)
class PronunciationResult:
    text: str
    tokens: tuple[TokenPronunciations, ...]

    @property
    def unknown_words(self) -> tuple[str, ...]:
        return tuple(token.normalized for token in self.tokens if not token.known)


@dataclass
class ResolutionOptions:
    include_variants: bool = True
    max_hypotheses_per_token: int = 4
    allow_repairs: bool = True


def syllabify(phonemes: tuple[str, ...] | list[str]) -> tuple[tuple[str, ...], ...]:
    """Infer approximate syllable boundaries by maximizing legal onsets.

    CMUdict marks vowel nuclei and stress, not syllable boundaries. This helper
    therefore exposes a documented approximation rather than authoritative
    syllabification.
    """
    phones = list(phonemes)
    nuclei = [i for i, p in enumerate(phones) if is_vowel(p)]
    if not nuclei:
        return (tuple(phones),) if phones else ()
    boundaries: list[tuple[int, int]] = []
    syllable_start = 0
    for idx, nucleus in enumerate(nuclei):
        end = len(phones) if idx == len(nuclei) - 1 else None
        if end is None:
            next_nucleus = nuclei[idx + 1]
            gap = phones[nucleus + 1 : next_nucleus]
            onset_len = 0
            for size in range(min(3, len(gap)), 0, -1):
                candidate = "".join(p.rstrip("012") for p in gap[-size:])
                if candidate in LEGAL_ONSETS:
                    onset_len = size
                    break
            else:
                onset_len = 1 if len(gap) == 1 else 0
            end = next_nucleus - onset_len
        boundaries.append((syllable_start, end))
        syllable_start = end
    return tuple(tuple(phones[start:end]) for start, end in boundaries if start < end)


def normalize_word(word: str) -> str:
    word = unicodedata.normalize("NFKC", word).replace("’", "'").lower()
    return word.strip("'\"")


def fold_accents(word: str) -> str:
    return unicodedata.normalize("NFKD", word).encode("ascii", "ignore").decode()


class PronunciationResolver:
    """Resolve English text to pronunciation hypotheses with provenance."""

    def __init__(self, lexicon: PronunciationLexicon | None = None, overrides: dict[str, str | list[str]] | None = None, use_g2p: bool = True):
        self.lexicon = lexicon or PronunciationLexicon.default()
        # When use_g2p is true and the optional g2p-en package is importable,
        # out-of-vocabulary words fall back to neural prediction. This makes
        # output depend on the environment; coverage output reports g2p_active
        # and per-hypothesis provenance marks predictions as g2p-en so the
        # difference is visible rather than silent.
        self.use_g2p = use_g2p
        self._g2p_cache: dict[tuple[str, bool], tuple[str, ...] | None] = {}
        self.overrides: dict[str, list[str]] = {}
        for key, value in (overrides or {}).items():
            self.overrides[normalize_word(key)] = [value] if isinstance(value, str) else list(value)

    def _entry_hypotheses(self, word: str, entries: list[LexiconEntry], transformations: tuple[str, ...] = ()) -> list[Pronunciation]:
        return [
            Pronunciation(
                phonemes=entry.phonemes,
                provenance=entry.provenance,
                source_word=entry.word,
                variant=entry.variant,
                transformations=transformations,
            )
            for entry in entries
        ]

    def lookup_word(self, word: str, options: ResolutionOptions | None = None) -> tuple[Pronunciation, ...]:
        options = options or ResolutionOptions()
        normalized = normalize_word(word)
        candidates: list[Pronunciation] = []

        if normalized in self.overrides:
            for idx, phones in enumerate(self.overrides[normalized], 1):
                candidates.append(
                    Pronunciation(tuple(phones.split()), "user_override", normalized, idx)
                )

        entries = self.lexicon.lookup(normalized)
        candidates.extend(self._entry_hypotheses(normalized, entries))

        folded = fold_accents(normalized)
        if folded != normalized:
            candidates.extend(
                Pronunciation(p.phonemes, p.provenance, p.source_word, p.variant, p.transformations + ("accent-folding",))
                for p in self._entry_hypotheses(folded, self.lexicon.lookup(folded))
            )

        if not candidates and options.allow_repairs:
            candidates.extend(self._repair_hypotheses(normalized))

        if not candidates and self.use_g2p:
            # The cache key must include casing: all-caps tokens are spelled
            # letter by letter while their lowercase forms go through the
            # neural model, so "HODL" and "hodl" are different predictions.
            cache_key = (normalized, word.strip().isupper())
            if cache_key not in self._g2p_cache:
                try:
                    from .g2p import pronounce_word
                    self._g2p_cache[cache_key] = pronounce_word(word)
                except Exception:
                    self._g2p_cache[cache_key] = None
            predicted = self._g2p_cache.get(cache_key)
            if predicted:
                candidates.append(Pronunciation(predicted, "g2p-en", normalized, 1, ("predicted-oov",)))

        deduped: list[Pronunciation] = []
        seen: set[tuple[tuple[str, ...], str, tuple[str, ...]]] = set()
        for item in candidates:
            key = (item.phonemes, item.provenance, item.transformations)
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        if not options.include_variants:
            dictionary = [p for p in deduped if p.provenance == "cmudict"]
            others = [p for p in deduped if p.provenance != "cmudict"]
            first_variants: list[Pronunciation] = []
            seen_sources: set[str | None] = set()
            for item in dictionary:
                if item.source_word not in seen_sources:
                    first_variants.append(item)
                    seen_sources.add(item.source_word)
            deduped = first_variants + others
        return tuple(deduped[: options.max_hypotheses_per_token])

    def _repair_hypotheses(self, normalized: str) -> list[Pronunciation]:
        repairs: list[Pronunciation] = []
        if normalized.endswith("in'") or normalized.endswith("in"):
            stem = normalized[:-3] + "g" if normalized.endswith("in'") else normalized + "g"
            entries = self.lexicon.lookup(stem)
            repairs.extend(
                Pronunciation(e.phonemes, e.provenance, e.word, e.variant, ("g-dropping",))
                for e in entries[:1]
            )
        if normalized.endswith("'s") and len(normalized) > 2:
            base_entries = self.lexicon.lookup(normalized[:-2])
            if base_entries:
                base = base_entries[0]
                final = base.phonemes[-1].rstrip("012")
                suffix = "S" if final in {"P", "T", "K", "F", "TH"} else "Z"
                repairs.append(
                    Pronunciation(base.phonemes + (suffix,), base.provenance, base.word, base.variant, ("possessive",))
                )
        if re.search(r"(.)\1\1", normalized):
            for collapsed in dict.fromkeys(
                (re.sub(r"(.)\1{2,}", r"\1\1", normalized), re.sub(r"(.)\1{2,}", r"\1", normalized))
            ):
                entries = self.lexicon.lookup(collapsed)
                if entries:
                    repairs.extend(
                        Pronunciation(e.phonemes, e.provenance, e.word, e.variant, ("elongated-spelling",))
                        for e in entries[:1]
                    )
                    break
        if "-" in normalized:
            pieces = [p for p in normalized.split("-") if p]
            piece_entries = [self.lexicon.lookup(piece) for piece in pieces]
            if pieces and all(piece_entries):
                phones: list[str] = []
                provenances: list[str] = []
                for entries in piece_entries:
                    phones.extend(entries[0].phonemes)
                    provenances.append(entries[0].word)
                repairs.append(
                    Pronunciation(tuple(phones), "compound-repair", "+".join(provenances), 1, ("hyphenated-compound",))
                )
        return repairs

    def pronounce(self, text: str, options: ResolutionOptions | None = None) -> PronunciationResult:
        options = options or ResolutionOptions()
        tokens: list[TokenPronunciations] = []
        for match in TOKEN_RE.finditer(text):
            raw = match.group(0)
            normalized = normalize_word(raw)
            tokens.append(
                TokenPronunciations(
                    text=raw,
                    normalized=normalized,
                    start=match.start(),
                    end=match.end(),
                    hypotheses=self.lookup_word(raw, options),
                )
            )
        return PronunciationResult(text=text, tokens=tuple(tokens))

    def phrase_streams(self, text: str, max_streams: int = 8) -> list[tuple[Pronunciation, ...]]:
        """Combine token hypotheses into a small beam of phrase-level streams.

        This is intentionally bounded: lexicon variants and repairs create a
        Cartesian product, while downstream retrieval only needs the most
        plausible handful of pronunciation hypotheses.
        """
        result = self.pronounce(text)
        streams: list[tuple[Pronunciation, ...]] = [()]
        for token in result.tokens:
            hypotheses = token.hypotheses[:2] or (Pronunciation((), "unresolved", token.normalized),)
            streams = [prefix + (hyp,) for prefix in streams for hyp in hypotheses][:max_streams]
        return streams
