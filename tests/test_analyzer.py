from lyric_engine.analyzer import analyze_rhymes


def test_verse_analyzer_reports_end_and_internal_rhymes():
    lyrics = """I hold the light and fold the night
The cat in the hat attacks the light
"""
    result = analyze_rhymes(lyrics)
    assert result["summary"]["line_count"] == 2
    assert result["lines"][0]["syllables"] > 0
    end_pairs = result["rhymes"]
    assert any(pair["a"]["span"] in {"night", "the night"} for pair in end_pairs)
    internal = result["internal_rhymes"]
    assert any({pair["a"]["span"], pair["b"]["span"]} == {"cat", "hat"} for pair in internal)
    assert all(item["evidence_type"] == "calculated_observation" for item in end_pairs + internal)


def test_unknown_words_are_listed_in_summary():
    result = analyze_rhymes("zzzqzx cat\nzzzqzx hat")
    assert "zzzqzx" in result["summary"]["unknown_words"]


def test_analyze_song_emits_dimensions_and_video_findings():
    from lyric_engine.analyzer import analyze_song

    lyrics = """I count the profit in the candlelight
a prophet reading numbers through the night
I write the ledger then I steal away
the night train carries what I feel today
"""
    result = analyze_song(lyrics)
    assert result["schema"] == "song-analysis-v1"
    assert result["coverage"]["known_word_rate"] > 0.95
    assert "end_rhyme_density" in result["dimensions"]
    assert result["dimensions"]["soundplay_density"]["status"] == "not_ready"
    assert all(row["percentile"] is None for row in result["dimensions"].values())
    assert result["top_findings"]
    assert all("interest_rank" in item["display"] for item in result["top_findings"])
    internal_spans = {span for pair in result["evidence"]["internal_rhymes"] for span in (pair["a"]["span"], pair["b"]["span"])}
    assert "the" not in internal_spans and "i" not in internal_spans


def test_unresolved_end_word_does_not_borrow_previous_tail():
    # If the final word is unresolvable, the two-word ending must not fall
    # back to the previous word's tail; otherwise "on zzzqzx" would spuriously
    # rhyme with "on".
    lyrics = """the signal is on zzzqzx
the light is still on
another line about the sun
"""
    result = analyze_rhymes(lyrics)
    end_spans = {pair["a"]["span"] for pair in result["rhymes"]} | {pair["b"]["span"] for pair in result["rhymes"]}
    assert not any("zzzqzx" in span for span in end_spans)
    chains = result["exact_tail_chains"]
    assert not any("zzzqzx" in item["end_word"] for chain in chains for item in chain)


def test_resolver_overrides_reach_pair_scoring():
    from lyric_engine.lexicon import PronunciationLexicon
    from lyric_engine.pronunciation import PronunciationResolver

    resolver = PronunciationResolver(PronunciationLexicon.default(), overrides={"zzzx": "K AE1 T S"})
    lyrics = """I keep a zzzx today
the cats run away
"""
    result = analyze_rhymes(lyrics, resolver=resolver)
    assert result["rhymes"], "override pronunciation should let zzzx participate in end rhyme"


def test_end_density_is_not_combinatorial():
    # Four lines all ending in perfect rhymes should not produce a density
    # above the greedy non-overlapping link count of two pairs.
    lyrics = """the cat
the hat
the bat
the rat
"""
    result = analyze_rhymes(lyrics)
    assert len(result["rhymes"]) >= 3
    from lyric_engine.analyzer import analyze_song

    song = analyze_song(lyrics)
    assert song["dimensions"]["end_rhyme_density"]["raw"] <= 0.5 + 1e-9


def test_repeated_hook_lines_are_not_recounted():
    lyrics = """I see the light
you feel the night
I see the light
you feel the night
I see the light
you feel the night
"""
    result = analyze_rhymes(lyrics)
    assert result["summary"]["duplicate_lines_excluded"] == 4
    assert result["summary"]["active_line_count"] == 2


def test_grammatical_ending_echo_flags_in_ing_pairs():
    lyrics = """they saw him thievin
and left him grieving
"""
    result = analyze_rhymes(lyrics)
    pair = next((p for p in result["rhymes"] if "thievin" in p["a"]["span"] or "thievin" in p["b"]["span"]), None)
    assert pair is not None
    assert pair["morphological_echo"] is True
