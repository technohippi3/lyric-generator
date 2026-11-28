"""Interpretable weighted phoneme sequence alignment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

from .phoneme import base_phoneme, is_vowel, phoneme_distance, stress_of


@dataclass(frozen=True)
class AlignmentOp:
    op: str
    a: str | None
    b: str | None
    cost: float
    a_index: int | None
    b_index: int | None


@dataclass(frozen=True)
class AlignmentResult:
    cost: float
    normalized_cost: float
    similarity: float
    operations: tuple[AlignmentOp, ...]

    def to_dict(self) -> dict:
        return {
            "cost": self.cost,
            "normalized_cost": self.normalized_cost,
            "similarity": self.similarity,
            "operations": [asdict(op) for op in self.operations],
        }


def align_sequences(
    a: Iterable[str],
    b: Iterable[str],
    insertion_cost: float = 0.85,
    deletion_cost: float = 0.85,
) -> AlignmentResult:
    """Minimum-cost phoneme alignment using articulatory substitution costs."""
    xs, ys = list(a), list(b)
    n, m = len(xs), len(ys)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + deletion_cost
        back[i][0] = "delete"
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + insertion_cost
        back[0][j] = "insert"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = phoneme_distance(xs[i - 1], ys[j - 1])
            choices = [
                (dp[i - 1][j - 1] + sub_cost, "match" if sub_cost == 0 else "substitute"),
                (dp[i - 1][j] + deletion_cost, "delete"),
                (dp[i][j - 1] + insertion_cost, "insert"),
            ]
            # Prefer diagonal moves on exact ties; then deletion; then insertion.
            cost, op = min(choices, key=lambda item: (item[0], {"match": 0, "substitute": 0, "delete": 1, "insert": 2}[item[1]]))
            dp[i][j] = cost
            back[i][j] = op

    ops: list[AlignmentOp] = []
    i, j = n, m
    while i or j:
        op = back[i][j]
        if op in {"match", "substitute"}:
            assert op is not None
            sub_cost = phoneme_distance(xs[i - 1], ys[j - 1])
            ops.append(AlignmentOp(op, xs[i - 1], ys[j - 1], sub_cost, i - 1, j - 1))
            i -= 1
            j -= 1
        elif op == "delete":
            ops.append(AlignmentOp("delete", xs[i - 1], None, deletion_cost, i - 1, None))
            i -= 1
        elif op == "insert":
            ops.append(AlignmentOp("insert", None, ys[j - 1], insertion_cost, None, j - 1))
            j -= 1
        else:
            break
    ops.reverse()
    cost = dp[n][m]
    norm = cost / max(n, m, 1)
    return AlignmentResult(cost=cost, normalized_cost=norm, similarity=max(0.0, 1.0 - norm), operations=tuple(ops))


def vowels(seq: Iterable[str], strip: bool = True) -> tuple[str, ...]:
    values = [p for p in seq if is_vowel(p)]
    return tuple(base_phoneme(p) if strip else p for p in values)


def consonants(seq: Iterable[str], strip: bool = True) -> tuple[str, ...]:
    values = [p for p in seq if not is_vowel(p)]
    return tuple(base_phoneme(p) if strip else p for p in values)


def stress_similarity(a: Iterable[str], b: Iterable[str]) -> float:
    """Simple positional stress compatibility over vowel nuclei."""
    sa = [stress_of(p) or 0 for p in a if is_vowel(p)]
    sb = [stress_of(p) or 0 for p in b if is_vowel(p)]
    if not sa or not sb:
        return 0.0
    length = max(len(sa), len(sb))
    matches = 0
    for x, y in zip(sa, sb):
        if x == y or {x, y} <= {1, 2}:
            matches += 1
    return matches / length


def compare_pronunciations(a: Iterable[str], b: Iterable[str]) -> dict:
    """Full phonetic comparison with vowel/consonant component scores."""
    xa, xb = tuple(a), tuple(b)
    full = align_sequences(xa, xb)
    vowel = align_sequences(vowels(xa), vowels(xb), insertion_cost=0.7, deletion_cost=0.7)
    consonant = align_sequences(consonants(xa), consonants(xb), insertion_cost=0.7, deletion_cost=0.7)
    return {
        "phonemes_a": list(xa),
        "phonemes_b": list(xb),
        "full": full.to_dict(),
        "vowel_correspondence": vowel.similarity,
        "consonant_correspondence": consonant.similarity,
        "stress_compatibility": stress_similarity(xa, xb),
        "vowel_alignment": vowel.to_dict(),
        "consonant_alignment": consonant.to_dict(),
    }
