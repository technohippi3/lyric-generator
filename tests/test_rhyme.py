from lyric_engine.alignment import compare_pronunciations
from lyric_engine.rhyme import RhymeIndex, compare_rhyme


def test_general_phonetic_similarity_is_directionally_sensible():
    close = compare_pronunciations(("K", "AE1", "T"), ("K", "AE1", "D"))
    distant = compare_pronunciations(("K", "AE1", "T"), ("W", "OW1", "SH"))
    assert close["full"]["similarity"] > distant["full"]["similarity"]
    assert close["full"]["operations"]


def test_perfect_multisyllabic_slant_and_crossword_rhyme():
    cat_hat = compare_rhyme("cat", "hat")["best"]
    assert cat_hat["classification"] == "perfect"
    assert cat_hat["rhyme_strength"] == 1.0

    multi = compare_rhyme("ability", "agility")["best"]
    assert multi["classification"] == "multisyllabic_perfect"
    assert multi["rhyme_strength"] > 0.85

    orange = compare_rhyme("orange", "door hinge")["best"]
    assert orange["classification"] == "slant"
    assert orange["anchor_mode"] == "first_stressed"

    repetition = compare_rhyme("cat", "cat")["best"]
    assert repetition["repetition"] is True
    assert repetition["novel_rhyme"] is False


def test_negative_rhyme_example_is_not_overclaimed():
    result = compare_rhyme("cat", "dog")["best"]
    assert result["classification"] == "none"
    assert result["rhyme_strength"] < 0.55


def test_rhyme_index_returns_exact_matches_and_applies_constraints():
    index = RhymeIndex()
    result = index.search("cat", max_results=10)
    words = [item["word"] for item in result["results"]]
    assert "hat" in words or "bat" in words
    assert "cat" not in words
    assert all(item["classification"] in {"perfect", "slant", "multisyllabic_perfect"} for item in result["results"])

    one_syllable = index.search("cat", max_results=10, syllables=1)
    assert all(item["syllables"] == 1 for item in one_syllable["results"])


def test_rhyme_index_flags_shared_suffix_echoes():
    result = RhymeIndex().search("ability", max_results=5)
    possibility = next(item for item in result["results"] if item["word"] == "possibility")
    assert possibility["morphological_echo"] is True
    assert possibility["shared_orthographic_suffix"] == "bility"
