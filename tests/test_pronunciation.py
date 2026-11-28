from lyric_engine.lexicon import PronunciationLexicon
from lyric_engine.pronunciation import PronunciationResolver, syllabify


def test_default_lexicon_loads_entries_and_variants():
    lexicon = PronunciationLexicon.default()
    assert len(lexicon) > 100000
    entry = lexicon.lookup("orange")[0]
    assert entry.phonemes
    assert entry.provenance == "cmudict"
    assert len(lexicon.lookup("a")) >= 2


def test_pronounce_preserves_offsets_stress_and_syllable_nuclei():
    resolver = PronunciationResolver()
    result = resolver.pronounce("Ice cream")
    assert [token.text for token in result.tokens] == ["Ice", "cream"]
    assert result.tokens[0].start == 0
    assert result.tokens[1].start == 4
    ice = result.tokens[0].hypotheses[0]
    assert ice.phonemes == ("AY1", "S")
    assert ice.syllable_count == 1
    assert ice.stress_pattern == (1,)


def test_syllabification_is_vowel_based_and_bounded():
    syllables = syllabify(("S", "T", "R", "EH1", "NG", "TH"))
    assert len(syllables) == 1
    assert tuple(phone for syllable in syllables for phone in syllable) == ("S", "T", "R", "EH1", "NG", "TH")
    multi = syllabify(("K", "AE1", "T", "AH0", "P", "IH0", "L", "ER0"))
    assert len(multi) == 4


def test_user_override_and_repairs_carry_provenance():
    resolver = PronunciationResolver(overrides={"xylophone": "Z AY1 L AH0 F OW2 N"})
    override = resolver.lookup_word("xylophone")[0]
    assert override.provenance == "user_override"
    running = resolver.lookup_word("runnin")
    assert running
    assert "g-dropping" in running[0].transformations


def test_unknown_words_are_reported():
    resolver = PronunciationResolver()
    result = resolver.pronounce("zzzqzx unknownable")
    assert "zzzqzx" in result.unknown_words
