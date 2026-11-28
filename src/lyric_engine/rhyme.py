"""Rhyme-tail extraction, interpretable rhyme scoring and rhyme retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .alignment import align_sequences, compare_pronunciations, consonants, stress_similarity, vowels
from .lexicon import LexiconEntry, PronunciationLexicon
from .phoneme import base_phoneme, is_vowel, phoneme_distance, stress_of, strip_stress
from .pronunciation import Pronunciation, PronunciationResolver, normalize_word


@dataclass(frozen=True)
class RhymeTail:
    phonemes: tuple[str, ...]
    anchor_index: int
    nuclei_count: int
    stress_pattern: tuple[int, ...]

    @property
    def key(self) -> tuple[str, ...]:
        return strip_stress(self.phonemes)


def rhyme_tail(phonemes: tuple[str, ...] | list[str], anchor: str = "last_stressed") -> RhymeTail:
    """Extract the rhyme-relevant tail from a phoneme sequence.

    The default anchor is the final lexically stressed vowel. If no stressed
    vowel exists, the final vowel is used. The tail includes that vowel and
    everything after it.
    """
    phones = tuple(phonemes)
    vowel_indices = [i for i, p in enumerate(phones) if is_vowel(p)]
    if not vowel_indices:
        return RhymeTail(phones, 0, 0, ())
    if anchor == "last_vowel":
        anchor_index = vowel_indices[-1]
    elif anchor == "first_stressed":
        stressed = [i for i in vowel_indices if (stress_of(phones[i]) or 0) == 1]
        if not stressed:
            stressed = [i for i in vowel_indices if (stress_of(phones[i]) or 0) == 2]
        anchor_index = stressed[0] if stressed else vowel_indices[-1]
    else:
        # Prefer primary stress. CMU secondary-stress annotations are noisy and
        # often appear on final reduced vowels; treating them as rhyme anchors
        # makes long words spuriously rhyme with their final syllable.
        stressed = [i for i in vowel_indices if (stress_of(phones[i]) or 0) == 1]
        if not stressed:
            stressed = [i for i in vowel_indices if (stress_of(phones[i]) or 0) == 2]
        anchor_index = stressed[-1] if stressed else vowel_indices[-1]
    tail = phones[anchor_index:]
    nuclei = [i for i, p in enumerate(tail) if is_vowel(p)]
    stresses = tuple(stress_of(tail[i]) or 0 for i in nuclei)
    return RhymeTail(tail, anchor_index, len(nuclei), stresses)


def score_rhyme_sequences(a: tuple[str, ...] | list[str], b: tuple[str, ...] | list[str], anchor: str = "auto") -> dict:
    """Score rhyme similarity between two phoneme sequences."""
    if anchor == "auto":
        last = _score_rhyme_sequences_at_anchor(tuple(a), tuple(b), "last_stressed")
        first = _score_rhyme_sequences_at_anchor(tuple(a), tuple(b), "first_stressed")
        best = first if first["rhyme_strength"] > last["rhyme_strength"] else last
        best["anchor_mode"] = "first_stressed" if best is first else "last_stressed"
        return best
    result = _score_rhyme_sequences_at_anchor(tuple(a), tuple(b), anchor)
    result["anchor_mode"] = anchor
    return result


def _score_rhyme_sequences_at_anchor(a: tuple[str, ...], b: tuple[str, ...], anchor: str) -> dict:
    ta, tb = rhyme_tail(a, anchor), rhyme_tail(b, anchor)
    tail_alignment = align_sequences(ta.phonemes, tb.phonemes)
    vowel_alignment = align_sequences(vowels(ta.phonemes), vowels(tb.phonemes), insertion_cost=0.7, deletion_cost=0.7)
    consonant_alignment = align_sequences(consonants(ta.phonemes), consonants(tb.phonemes), insertion_cost=0.7, deletion_cost=0.7)
    stress_compat = stress_similarity(ta.phonemes, tb.phonemes)
    length_ratio = min(ta.nuclei_count, tb.nuclei_count) / max(ta.nuclei_count, tb.nuclei_count, 1)
    vowel_corr = vowel_alignment.similarity
    consonant_corr = consonant_alignment.similarity
    # Two empty coda sequences align vacuously at similarity 1.0, which would
    # give open-syllable pairs a free consonant term. When neither side has
    # tail consonants there is no consonant evidence either way, so the
    # consonant weight redistributes onto the vowel term instead of being
    # credited as correspondence.
    open_syllable_pair = not consonants(ta.phonemes) and not consonants(tb.phonemes)
    # Stress compatibility gates rhyme quality but cannot by itself create a
    # rhyme: two unrelated stressed monosyllables should remain weak even when
    # their metrical shapes match exactly.
    # The vowel is the rhyme in this genre: coda consonants modulate how
    # clean a rhyme is, but performer rhymes routinely ignore or mismatch
    # codas (take/gate, sun/come, do/crews) while never tolerating a vowel
    # mismatch. The weights reflect that hierarchy.
    if open_syllable_pair:
        raw_strength = 0.90 * vowel_corr + 0.10 * stress_compat
    else:
        raw_strength = 0.65 * vowel_corr + 0.25 * consonant_corr + 0.10 * stress_compat
    strength = raw_strength * (0.65 + 0.35 * length_ratio)

    anchor_vowel_corr = 0.0
    if ta.phonemes and tb.phonemes and is_vowel(ta.phonemes[0]) and is_vowel(tb.phonemes[0]):
        anchor_vowel_corr = 1.0 - phoneme_distance(ta.phonemes[0], tb.phonemes[0])

    exact = ta.key == tb.key
    if exact and ta.nuclei_count >= 2 and tb.nuclei_count >= 2:
        classification = "multisyllabic_perfect"
    elif exact:
        classification = "perfect"
    # Slant is categorical on the anchor vowel, then disjunctive on support:
    # the vowel is essentially identical, or the consonant frame reinforces a
    # near vowel (rent/wind, peelin/illin), or the vowel melody of the whole
    # tail matches even when consonants do not (elementary/misery).
    elif strength >= 0.68 and anchor_vowel_corr >= 0.78 and (
        anchor_vowel_corr >= 0.97
        or consonant_corr >= 0.70
        or vowel_corr >= 0.90
    ):
        classification = "slant"
    elif vowel_corr >= 0.78 and consonant_corr < 0.58:
        classification = "assonance"
    elif consonant_corr >= 0.78 and vowel_corr < 0.58:
        classification = "consonance"
    else:
        classification = "none"

    return {
        "classification": classification,
        "rhyme_strength": round(strength, 6),
        "phonetic_similarity": round(tail_alignment.similarity, 6),
        "vowel_correspondence": round(vowel_corr, 6),
        "anchor_vowel_correspondence": round(anchor_vowel_corr, 6),
        "consonant_correspondence": round(consonant_corr, 6),
        "open_syllable_pair": open_syllable_pair,
        "stress_compatibility": round(stress_compat, 6),
        "tail_a": list(ta.phonemes),
        "tail_b": list(tb.phonemes),
        "tail_key_a": list(ta.key),
        "tail_key_b": list(tb.key),
        "nuclei_a": ta.nuclei_count,
        "nuclei_b": tb.nuclei_count,
        "alignment": tail_alignment.to_dict(),
    }


def joined_pronunciation(hypotheses: tuple[Pronunciation, ...] | list[Pronunciation]) -> Pronunciation:
    phonemes: list[str] = []
    provenance: set[str] = set()
    transformations: list[str] = []
    for hyp in hypotheses:
        phonemes.extend(hyp.phonemes)
        provenance.add(hyp.provenance)
        transformations.extend(hyp.transformations)
    return Pronunciation(tuple(phonemes), "+".join(sorted(provenance)), None, 1, tuple(dict.fromkeys(transformations)))


def _top_phrase_pronunciations(text: str, resolver: PronunciationResolver, max_streams: int = 4) -> list[Pronunciation]:
    streams = resolver.phrase_streams(text, max_streams=max_streams)
    return [joined_pronunciation(stream) for stream in streams]


def compare_rhyme(a: str, b: str, resolver: PronunciationResolver | None = None, max_pairs: int = 8, anchor: str = "auto") -> dict:
    """Compare two words or phrases, returning the best pair and evidence."""
    resolver = resolver or PronunciationResolver()
    pron_a = _top_phrase_pronunciations(a, resolver)
    pron_b = _top_phrase_pronunciations(b, resolver)
    comparisons: list[dict] = []
    repetition = normalize_word(a) == normalize_word(b)
    for ia, pa in enumerate(pron_a):
        for ib, pb in enumerate(pron_b):
            score = score_rhyme_sequences(pa.phonemes, pb.phonemes, anchor=anchor)
            comparisons.append(
                {
                    "a_hypothesis": ia,
                    "b_hypothesis": ib,
                    "a_provenance": pa.provenance,
                    "b_provenance": pb.provenance,
                    "a_transformations": list(pa.transformations),
                    "b_transformations": list(pb.transformations),
                    **score,
                }
            )
    comparisons.sort(key=lambda item: item["rhyme_strength"], reverse=True)
    best = comparisons[0] if comparisons else None
    if best is not None:
        best = dict(best)
        best["a_phonemes"] = list(pron_a[best["a_hypothesis"]].phonemes)
        best["b_phonemes"] = list(pron_b[best["b_hypothesis"]].phonemes)
        best["repetition"] = repetition
        if repetition and best["classification"] in {"perfect", "multisyllabic_perfect", "slant"}:
            best["novel_rhyme"] = False
        else:
            best["novel_rhyme"] = True
    return {
        "a": a,
        "b": b,
        "best": best,
        "comparisons": comparisons[:max_pairs],
        "unresolved_a": resolver.pronounce(a).unknown_words,
        "unresolved_b": resolver.pronounce(b).unknown_words,
    }


def shared_orthographic_suffix(a: str, b: str) -> str:
    """Longest shared lowercase suffix; a shallow echo heuristic, not a morpheme parser."""
    a, b = normalize_word(a), normalize_word(b)
    size = 0
    limit = min(len(a), len(b))
    while size < limit and a[-size - 1] == b[-size - 1]:
        size += 1
    return a[len(a) - size :] if size else ""


class RhymeIndex:
    """Deterministic rhyme index over CMUdict entries."""

    def __init__(self, lexicon: PronunciationLexicon | None = None):
        self.lexicon = lexicon or PronunciationLexicon.default()
        self.exact_index: dict[tuple[str, ...], list[LexiconEntry]] = {}
        self.final_vowel_index: dict[str, list[LexiconEntry]] = {}
        self.final_coda_index: dict[str, list[LexiconEntry]] = {}
        self.tail_cache: dict[tuple[str, int], RhymeTail] = {}
        for entry in self.lexicon.all_entries():
            tail = rhyme_tail(entry.phonemes)
            self.tail_cache[(entry.word, entry.variant)] = tail
            self.exact_index.setdefault(tail.key, []).append(entry)
            tail_vowels = vowels(tail.phonemes)
            tail_consonants = consonants(tail.phonemes)
            if tail_vowels:
                self.final_vowel_index.setdefault(tail_vowels[-1], []).append(entry)
            if tail_consonants:
                self.final_coda_index.setdefault(tail_consonants[-1], []).append(entry)

    def _coarse_candidate_score(self, target_tail: RhymeTail, entry: LexiconEntry) -> float:
        tail = self.tail_cache[(entry.word, entry.variant)]
        if tail.key == target_tail.key:
            return 1.0
        tv, ev = vowels(target_tail.phonemes), vowels(tail.phonemes)
        tc, ec = consonants(target_tail.phonemes), consonants(tail.phonemes)
        score = 0.0
        if tv and ev and tv[-1] == ev[-1]:
            score += 0.28
        if tc and ec and tc[-1] == ec[-1]:
            score += 0.24
        positional = sum(1 for a, b in zip(tv, ev) if a == b) / max(len(tv), len(ev), 1)
        score += 0.24 * positional
        shared_coda = len(set(tc) & set(ec)) / max(len(set(tc)), 1)
        score += 0.12 * shared_coda
        length_ratio = min(tail.nuclei_count, target_tail.nuclei_count) / max(tail.nuclei_count, target_tail.nuclei_count, 1)
        score += 0.12 * length_ratio
        return score

    def search(
        self,
        target: str,
        max_results: int = 25,
        include_slant: bool = True,
        min_strength: float = 0.58,
        syllables: int | None = None,
        min_syllables: int | None = None,
        max_syllables: int | None = None,
        exclude_identical: bool = True,
        stress_pattern: list[int] | tuple[int, ...] | str | None = None,
        min_commonness: float | None = None,
        frequency_table=None,
        resolver: PronunciationResolver | None = None,
        anchor: str = "last_stressed",
    ) -> dict:
        resolver = resolver or PronunciationResolver(self.lexicon)
        target_prons = _top_phrase_pronunciations(target, resolver, max_streams=2)
        if not target_prons or not target_prons[0].phonemes:
            return {"target": target, "results": [], "error": "target_unresolved"}
        target_pron = target_prons[0]
        target_tail = rhyme_tail(target_pron.phonemes)
        target_key = target_tail.key
        target_norm = normalize_word(target)

        candidate_ids: set[tuple[str, int]] = set()
        candidates: list[LexiconEntry] = []
        def add(entries: list[LexiconEntry]) -> None:
            for entry in entries:
                key = (entry.word, entry.variant)
                if key not in candidate_ids:
                    candidate_ids.add(key)
                    candidates.append(entry)

        add(self.exact_index.get(target_key, []))
        if include_slant:
            target_vowels = vowels(target_tail.phonemes)
            target_consonants = consonants(target_tail.phonemes)
            if target_vowels:
                add(self.final_vowel_index.get(target_vowels[-1], []))
            if target_consonants:
                add(self.final_coda_index.get(target_consonants[-1], []))

        coarse_budget = min(len(candidates), max(600, max_results * 30))
        if include_slant and len(candidates) > coarse_budget:
            exact_keys = {(entry.word, entry.variant) for entry in self.exact_index.get(target_key, [])}
            coarse = sorted(
                candidates,
                key=lambda entry: ((entry.word, entry.variant) in exact_keys, self._coarse_candidate_score(target_tail, entry)),
                reverse=True,
            )[:coarse_budget]
            candidates = coarse

        if isinstance(stress_pattern, str):
            desired_stress = tuple(int(ch) for ch in stress_pattern if ch in "012")
        elif stress_pattern is None:
            desired_stress = None
        else:
            desired_stress = tuple(int(x) for x in stress_pattern)

        scored: list[dict] = []
        for entry in candidates:
            if exclude_identical and entry.word == target_norm:
                continue
            entry_syllables = sum(1 for p in entry.phonemes if is_vowel(p))
            if syllables is not None and entry_syllables != syllables:
                continue
            if min_syllables is not None and entry_syllables < min_syllables:
                continue
            if max_syllables is not None and entry_syllables > max_syllables:
                continue
            if desired_stress is not None:
                entry_stress = tuple(stress_of(p) or 0 for p in entry.phonemes if is_vowel(p))
                if entry_stress != desired_stress:
                    continue
            commonness = None
            if frequency_table is not None:
                commonness = frequency_table.normalized_score(entry.word)
                if min_commonness is not None and commonness < min_commonness:
                    continue
            elif min_commonness is not None:
                continue
            score = score_rhyme_sequences(target_pron.phonemes, entry.phonemes, anchor=anchor)
            if score["classification"] == "none" or score["rhyme_strength"] < min_strength:
                continue
            scored.append(
                {
                    "word": entry.word,
                    "variant": entry.variant,
                    "phonemes": list(entry.phonemes),
                    "syllables": entry_syllables,
                    "classification": score["classification"],
                    "rhyme_strength": score["rhyme_strength"],
                    "vowel_correspondence": score["vowel_correspondence"],
                    "consonant_correspondence": score["consonant_correspondence"],
                    "stress_compatibility": score["stress_compatibility"],
                    "tail": score["tail_b"],
                    "commonness": commonness,
                    "shared_orthographic_suffix": shared_orthographic_suffix(target_norm, entry.word),
                    "morphological_echo": len(shared_orthographic_suffix(target_norm, entry.word)) >= 4,
                }
            )
        scored.sort(key=lambda item: (item["rhyme_strength"], -item["syllables"]), reverse=True)
        return {
            "target": target,
            "target_phonemes": list(target_pron.phonemes),
            "target_tail": list(target_tail.phonemes),
            "candidate_count": len(candidates),
            "results": scored[:max_results],
        }


@lru_cache(maxsize=1)
def default_rhyme_index() -> RhymeIndex:
    return RhymeIndex()


def find_rhymes(target: str, constraints: dict | None = None) -> dict:
    constraints = constraints or {}
    return default_rhyme_index().search(target, **constraints)
