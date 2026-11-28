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
