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


def test_shared_terminal_frame_is_repetition_not_rhyme():
    # Two distinct lines that both end in the same multi-word frame are a
    # refrain variant, not a rhyme event: the shared words are repetition.
    from lyric_engine.analyzer import analyze_rhymes

    lyrics = "I see no changes, that's just the way it is\nBut things changed, that's the way it is\nA cat in a hat\nA dog wearing a hat is bad"
    result = analyze_rhymes(lyrics)
    line_pairs = {
        tuple(sorted((pair["a"]["line"], pair["b"]["line"])))
        for pair in result["rhymes"]
    }
    assert (0, 1) not in line_pairs


def test_unrelated_endings_still_generate_pairs():
    from lyric_engine.analyzer import analyze_rhymes

    lyrics = "The cat sat on the mat\nHe wore a big red hat\nThe dog ran fast today\nI have nothing more to say"
    result = analyze_rhymes(lyrics)
    line_pairs = {
        tuple(sorted((pair["a"]["line"], pair["b"]["line"])))
        for pair in result["rhymes"]
    }
    assert (0, 1) in line_pairs or (2, 3) in line_pairs


def test_trailing_parenthetical_backing_vocals_not_endings():
    # The backing-vocal echo in parentheses is not the line's ending: the
    # lead vocal ends at "the way it is", and once it does the two lines
    # share a terminal frame, so they are repetition rather than rhyme.
    from lyric_engine.analyzer import _line_report, analyze_rhymes
    from lyric_engine.pronunciation import PronunciationResolver

    line = "That's just the way it is (that's just the way it is for us)"
    report = _line_report(line, 0, PronunciationResolver())
    assert report["end_word"] == "is"
    assert report["text"] == line

    lyrics = "But things changed, that's the way it is\nThat's just the way it is (that's just the way it is for us)\nThe cat wore a hat\nI saw a bat"
    result = analyze_rhymes(lyrics)
    line_pairs = {
        tuple(sorted((pair["a"]["line"], pair["b"]["line"])))
        for pair in result["rhymes"]
    }
    assert (0, 1) not in line_pairs
