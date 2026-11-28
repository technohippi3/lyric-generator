"""ARPAbet phoneme utilities and interpretable articulatory distances."""

from __future__ import annotations

import re
from dataclasses import dataclass

VOWELS = frozenset(
    "AA AE AH AO EH ER IH IY UH UW AY AW EY OW OY".split()
)

CONSONANTS = frozenset(
    "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
)

_STRESS_RE = re.compile(r"^([A-Z]+)([012])?$")


def split_stress(phoneme: str) -> tuple[str, int | None]:
    """Return (base phoneme, lexical stress) for a CMU-style phoneme."""
    match = _STRESS_RE.match(phoneme)
    if not match:
        return phoneme, None
    base, stress = match.groups()
    return base, int(stress) if stress is not None else None


def base_phoneme(phoneme: str) -> str:
    return split_stress(phoneme)[0]


def stress_of(phoneme: str) -> int | None:
    return split_stress(phoneme)[1]


def is_vowel(phoneme: str) -> bool:
    return base_phoneme(phoneme) in VOWELS


def is_consonant(phoneme: str) -> bool:
    return base_phoneme(phoneme) in CONSONANTS


def strip_stress(seq: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(base_phoneme(p) for p in seq)


@dataclass(frozen=True)
class VowelFeatures:
    height: float
    backness: float
    rounded: bool
    tense: bool
    diphthong: bool = False
    rhotic: bool = False


# Coarse articulatory values. These are not intended as a complete phonological
# account; they are stable, inspectable features for substitution costs.
VOWEL_FEATURES: dict[str, VowelFeatures] = {
    "AA": VowelFeatures(0.15, 0.85, False, True),
    "AE": VowelFeatures(0.15, 0.10, False, False),
    "AH": VowelFeatures(0.30, 0.65, False, False),
    "AO": VowelFeatures(0.35, 0.90, True, True),
    "EH": VowelFeatures(0.45, 0.20, False, False),
    "ER": VowelFeatures(0.45, 0.50, False, True, rhotic=True),
    "IH": VowelFeatures(0.85, 0.15, False, False),
    "IY": VowelFeatures(0.95, 0.10, False, True),
    "UH": VowelFeatures(0.85, 0.80, True, False),
    "UW": VowelFeatures(0.95, 0.90, True, True),
    "AY": VowelFeatures(0.25, 0.55, False, True, diphthong=True),
    "AW": VowelFeatures(0.25, 0.65, True, True, diphthong=True),
    "EY": VowelFeatures(0.55, 0.20, False, True, diphthong=True),
    "OW": VowelFeatures(0.55, 0.80, True, True, diphthong=True),
    "OY": VowelFeatures(0.45, 0.85, True, True, diphthong=True),
}


@dataclass(frozen=True)
class ConsonantFeatures:
    manner: str
    place: str
    voiced: bool


CONSONANT_FEATURES: dict[str, ConsonantFeatures] = {
    "P": ConsonantFeatures("stop", "bilabial", False),
    "B": ConsonantFeatures("stop", "bilabial", True),
    "T": ConsonantFeatures("stop", "alveolar", False),
    "D": ConsonantFeatures("stop", "alveolar", True),
    "K": ConsonantFeatures("stop", "velar", False),
    "G": ConsonantFeatures("stop", "velar", True),
    "CH": ConsonantFeatures("affricate", "postalveolar", False),
    "JH": ConsonantFeatures("affricate", "postalveolar", True),
    "F": ConsonantFeatures("fricative", "labiodental", False),
    "V": ConsonantFeatures("fricative", "labiodental", True),
    "TH": ConsonantFeatures("fricative", "dental", False),
    "DH": ConsonantFeatures("fricative", "dental", True),
    "S": ConsonantFeatures("fricative", "alveolar", False),
    "Z": ConsonantFeatures("fricative", "alveolar", True),
    "SH": ConsonantFeatures("fricative", "postalveolar", False),
    "ZH": ConsonantFeatures("fricative", "postalveolar", True),
    "HH": ConsonantFeatures("fricative", "glottal", False),
    "M": ConsonantFeatures("nasal", "bilabial", True),
    "N": ConsonantFeatures("nasal", "alveolar", True),
    "NG": ConsonantFeatures("nasal", "velar", True),
    "L": ConsonantFeatures("liquid", "alveolar", True),
    "R": ConsonantFeatures("liquid", "postalveolar", True),
    "W": ConsonantFeatures("glide", "labiovelar", True),
    "Y": ConsonantFeatures("glide", "palatal", True),
}

_PLACE_GROUPS = [
    {"bilabial", "labiodental", "labiovelar"},
    {"dental", "alveolar", "postalveolar", "palatal"},
    {"velar", "labiovelar"},
    {"glottal"},
]


def vowel_distance(a: str, b: str) -> float:
    """Coarse normalized distance between two ARPAbet vowels."""
    a, b = base_phoneme(a), base_phoneme(b)
    if a == b:
        return 0.0
    fa, fb = VOWEL_FEATURES.get(a), VOWEL_FEATURES.get(b)
    if fa is None or fb is None:
        return 1.0
    cost = 0.0
    cost += 0.34 * abs(fa.height - fb.height)
    cost += 0.26 * abs(fa.backness - fb.backness)
    cost += 0.13 * (fa.rounded != fb.rounded)
    cost += 0.16 * (fa.tense != fb.tense)
    cost += 0.12 * (fa.diphthong != fb.diphthong)
    cost += 0.18 * (fa.rhotic != fb.rhotic)
    return min(1.0, cost)


def consonant_distance(a: str, b: str) -> float:
    """Coarse normalized distance between two ARPAbet consonants."""
    a, b = base_phoneme(a), base_phoneme(b)
    if a == b:
        return 0.0
    fa, fb = CONSONANT_FEATURES.get(a), CONSONANT_FEATURES.get(b)
    if fa is None or fb is None:
        return 1.0
    same_place = fa.place == fb.place
    near_place = same_place or any(fa.place in g and fb.place in g for g in _PLACE_GROUPS)
    same_manner = fa.manner == fb.manner
    related_manner = (
        {fa.manner, fb.manner} <= {"stop", "affricate"}
        or {fa.manner, fb.manner} <= {"liquid", "glide"}
        or {fa.manner, fb.manner} <= {"stop", "nasal"}
    )
    cost = 0.0
    if not same_place:
        cost += 0.28 if near_place else 0.48
    if not same_manner:
        cost += 0.20 if related_manner else 0.38
    if fa.voiced != fb.voiced:
        cost += 0.18
    return min(1.0, cost)


def phoneme_distance(a: str, b: str, stress_weight: float = 0.12) -> float:
    """Distance between two phonemes, with optional lexical-stress mismatch."""
    ab, bb = base_phoneme(a), base_phoneme(b)
    if ab in VOWELS and bb in VOWELS:
        cost = vowel_distance(ab, bb)
    elif ab in CONSONANTS and bb in CONSONANTS:
        cost = consonant_distance(ab, bb)
    elif ab == bb:
        cost = 0.0
    else:
        cost = 1.0
    sa, sb = stress_of(a), stress_of(b)
    if ab in VOWELS and bb in VOWELS and sa is not None and sb is not None and sa != sb:
        stress_cost = 0.0 if {sa, sb} <= {1, 2} else stress_weight
        cost = min(1.0, cost + stress_cost)
    return cost


def one_edit_distance(a: tuple[str, ...] | list[str], b: tuple[str, ...] | list[str]) -> tuple[float, str] | None:
    """Cost and operation for sequences at most one insertion, deletion or substitution apart.

    Substitutions use articulatory feature distance. Insertions and deletions
    use a slightly higher cost for vowels than consonants. Returns None when
    more than one edit is required. Stress is ignored by callers that pass
    stress-stripped sequences.
    """
    a, b = tuple(a), tuple(b)
    if a == b:
        return 0.0, "exact"
    if len(a) == len(b):
        mismatches = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        if len(mismatches) != 1:
            return None
        i = mismatches[0]
        return phoneme_distance(a[i], b[i]), f"substitution@{i}"
    if abs(len(a) - len(b)) != 1:
        return None
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    for i in range(len(longer)):
        if longer[:i] + longer[i + 1 :] == shorter:
            inserted = longer[i]
            cost = 0.65 if is_vowel(inserted) else 0.55
            direction = "insertion" if len(b) > len(a) else "deletion"
            return cost, f"{direction}@{i}"
    return None
