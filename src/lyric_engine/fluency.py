"""Lightweight lexical-frequency and phrase-fluency scoring.

The built-in model is intentionally small and transparent. It is suitable for
bootstrapping and tests, not for a final ranking model. Larger unigram/bigram
count tables can be supplied as external TSV/CSV files after licence review.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

# Approximate ranks for frequent English function words and common short
# lexical items. These are used only when no external frequency table exists.
COMMON_WORDS = """
the of and a an to in is you that it he was for on are as with his they I at be this have from or one had by word but not what all were we when your can said there use each which she do how their if will up other about out many then them these so some her would make like him into time has look two more write go see number no way could people my than first water been call who oil its now find long down day did get come made may part over new sound take only little work know place year live me back give most very after thing our just name good sentence man think say great where help through much before line right too mean old any same tell boy follow came want show also around form three small set put end does another well large must big even such because turn here why ask went men read need land different home us move try kind hand picture again change off play spell air away animal house point page letter mother answer found study still learn should world high every near add food between own below country plant last school father keep tree never start city earth eye light thought head under story saw left few while along might close something seem next hard open example begin life always those both paper together got group often run important until children side feet car mile night walk white sea began grow took river four carry state once book hear stop without second later miss idea enough eat face watch far Indian real almost let above girl sometimes mountains cut young talk soon list song leave family it's being really fish north color war order south course surface inside century step minute front fact week street machine note mind against skin sky thousand yes inch piece object written perhaps spell am six outside everything don't can't i'm it's you're we're they're ice cream scream nice aim nice ocean notion night rate nitrate great ape gray day tape grade
""".split()

# Additional short phrases and oronym-relevant words that should not be
# treated as impossibly rare by the bootstrap model.
EXTRA_COMMON = """
icecream screaming iced ink stink praise swings wings nice iceman ocean
""".split()


class FrequencyTable:
    def __init__(self, counts: dict[str, float] | None = None):
        if counts is None:
            counts = {}
            for rank, word in enumerate(COMMON_WORDS + EXTRA_COMMON, 1):
                counts[word.lower()] = 1_000_000.0 / (rank + 8)
        self.counts = {str(k).lower(): float(v) for k, v in counts.items()}
        self.total = sum(self.counts.values()) or 1.0
        self.floor = min(self.counts.values()) / 20 if self.counts else 1e-9

    @classmethod
    def from_csv(cls, path: str | Path) -> "FrequencyTable":
        counts: dict[str, float] = {}
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                ngram = (row.get("ngram") or row.get("word") or "").strip().lower()
                if not ngram or " " in ngram:
                    continue
                freq = row.get("freq") or row.get("count") or row.get("frequency")
                if freq:
                    counts[ngram] = float(freq)
        return cls(counts)


    @classmethod
    def from_wordfreq(cls, language: str = "en", max_words: int = 60000) -> "FrequencyTable":
        """Build an optional adapter around the external `wordfreq` package.

        This is deliberately optional: the package's embedded lexical data has
        attribution/share-alike conditions and is not vendored into this
        project. Callers are responsible for reviewing those terms before
        redistribution or commercial use.
        """
        try:
            from wordfreq import top_n_list, zipf_frequency
        except ImportError as exc:
            raise RuntimeError("wordfreq is not installed") from exc
        counts = {}
        for word in top_n_list(language, max_words):
            counts[word.lower()] = 10.0 ** zipf_frequency(word, language)
        return cls(counts)

    def count(self, word: str) -> float:
        return self.counts.get(word.lower(), self.floor)

    def cost(self, word: str) -> float:
        """Negative log-probability-like lexical cost; lower is commoner."""
        return -math.log10(self.count(word) / self.total)

    def normalized_score(self, word: str) -> float:
        """Rough 0..1 commonness score for display and filtering."""
        cost = self.cost(word)
        return max(0.0, min(1.0, 1.0 - cost / 12.0))


class NGramFluency:
    """Small additive phrase scorer backed by optional uni/bigram counts."""

    def __init__(self, frequencies: FrequencyTable | None = None, bigram_counts: dict[tuple[str, str], float] | None = None, use_transitions: bool = True):
        self.frequencies = frequencies or FrequencyTable()
        self.bigram_counts = bigram_counts or {}
        self.use_transitions = use_transitions
        self.bigram_floor = min(self.bigram_counts.values()) / 20 if self.bigram_counts else 1e-6

    @classmethod
    def from_csvs(cls, unigram_path: str | Path | None = None, bigram_path: str | Path | None = None) -> "NGramFluency":
        frequencies = FrequencyTable.from_csv(unigram_path) if unigram_path else FrequencyTable()
        bigrams: dict[tuple[str, str], float] = {}
        if bigram_path:
            with open(bigram_path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    ngram = (row.get("ngram") or "").strip().lower()
                    parts = ngram.split()
                    if len(parts) != 2:
                        continue
                    freq = row.get("freq") or row.get("count") or row.get("frequency")
                    if freq:
                        bigrams[(parts[0], parts[1])] = float(freq)
        return cls(frequencies, bigrams)

    def transition_cost(self, left: str, right: str) -> float:
        key = (left.lower(), right.lower())
        if self.bigram_counts:
            observed = self.bigram_counts.get(key)
            if observed:
                return max(0.0, -math.log10(observed / max(self.frequencies.count(left), 1.0)))
            # Sparse bigram tables miss most legitimate transitions. Back off
            # primarily to the right unigram instead of assigning one flat
            # penalty to every unobserved pair.
            return 1.15 + 0.55 * self.frequencies.cost(right)
        # Without bigram evidence, use the right word's own rarity as a weak
        # proxy and add a small independence penalty.
        return 0.35 * self.frequencies.cost(right) + 0.5

    def phrase_cost(self, words: list[str] | tuple[str, ...]) -> float:
        if not words:
            return 999.0
        normalized = [w.lower() for w in words]
        lexical = sum(self.frequencies.cost(word) for word in normalized) / len(normalized)
        transitions = 0.0
        if len(normalized) > 1 and self.use_transitions:
            transitions = sum(
                self.transition_cost(a, b) for a, b in zip(normalized, normalized[1:])
            ) / (len(normalized) - 1)
        # A small per-boundary cost prevents the search from fragmenting every
        # target into one-phoneme function words without eliminating genuine
        # multiword oronyms.
        boundary = 0.45 * (len(normalized) - 1)
        grammaticality = 0.0
        incomplete_final = {"a", "an", "the", "or", "and", "but", "of", "to", "in", "on", "for", "with", "be", "are"}
        if normalized[-1] in incomplete_final:
            grammaticality += 1.35
        for left, right in zip(normalized, normalized[1:]):
            if left in {"a", "an", "the"} and right in {"be", "am", "are", "is", "was", "were"}:
                grammaticality += 1.15
            if left in {"or", "and", "but"} and right in {"or", "and", "but"}:
                grammaticality += 1.0
        return lexical + 0.45 * transitions + boundary + grammaticality

    def phrase_score(self, words: list[str] | tuple[str, ...]) -> float:
        cost = self.phrase_cost(words)
        return 1.0 / (1.0 + cost)
