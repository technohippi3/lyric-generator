"""Regression tests for the slant boundary, derived from the labeled fixture.

Each case is a performer-judgment pair from benchmarks/fixtures: pairs a
performer would use must classify as rhyme; pairs they would not must not.
"""

from lyric_engine.rhyme import compare_rhyme

RHYME = {"perfect", "multisyllabic_perfect", "slant"}


def classification(a: str, b: str) -> str:
    return compare_rhyme(a, b, anchor="last_stressed")["best"]["classification"]


def test_vowel_matched_coda_mismatch_pairs_are_rhymes():
    # take/gate, sun/come: same vowel, different but similar codas
    assert classification("take", "gate") in RHYME
    assert classification("sun", "come") in RHYME


def test_vowel_matched_asymmetric_coda_pairs_are_rhymes():
    # do/crews, die/right: one side open, extra coda consonant on the other
    assert classification("do", "crews") in RHYME
    assert classification("die", "right") in RHYME


def test_near_vowel_pairs_with_coda_support_are_rhymes():
    # rent/wind: near vowels reinforced by matching nasal+stop clusters
    assert classification("the rent", "the wind") in RHYME


def test_lax_vowel_confusions_are_not_rhymes():
    # up/em: strut and dress are distinct phoneme categories
    assert classification("cuffed up", "get em") not in RHYME


def test_vowel_mismatch_with_matching_coda_is_not_rhyme():
    # phone/again, that/it: consonant agreement cannot create a rhyme
    assert classification("phone", "again") not in RHYME
    assert classification("that", "it") not in RHYME


def test_open_syllable_near_vowels_are_not_rhymes():
    assert classification("see", "day") not in RHYME


def test_exact_pairs_remain_perfect():
    assert classification("cat", "hat") == "perfect"
    assert classification("be", "me") == "perfect"
