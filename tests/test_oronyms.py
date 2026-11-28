import pytest

from lyric_engine.oronyms import OronymSearcher, transformed_streams
from lyric_engine.phoneme import strip_stress
from lyric_engine.pronunciation import PronunciationResolver
from lyric_engine.rhyme import joined_pronunciation


@pytest.fixture(scope="module")
def searcher():
    return OronymSearcher()


def readings(output):
    found = {}
    for item in output["results"]:
        variants = [item] + item.get("members", [])
        for variant in variants:
            found.setdefault(tuple(variant["words"]), item)
    return found


def test_exact_oronym_ice_cream(searcher):
    output = searcher.search("ice cream", mode="exact", max_results=10)
    found = readings(output)
    assert ("i", "scream") in found
    assert found[("i", "scream")]["mode"] == "exact"
    assert found[("i", "scream")]["rank"] <= 3


def test_exact_oronym_article_resegmentation(searcher):
    output = searcher.search("a nice", mode="exact", max_results=10)
    found = readings(output)
    assert ("an", "ice") in found


def test_connected_affricate_seam_forward_and_reverse(searcher):
    forward = searcher.search("white shoes", mode="connected-speech", max_results=20)
    reverse = searcher.search("why choose", mode="connected-speech", max_results=20)
    assert ("why", "choose") in readings(forward)
    assert ("white", "shoes") in readings(reverse)
    assert readings(reverse)[("white", "shoes")]["transformations"]


def test_connected_h_deletion_equivalence(searcher):
    output = searcher.search("the stuffy nose", mode="connected-speech", max_results=30)
    assert ("the", "stuff", "he", "knows") in readings(output)


def test_transformed_streams_are_bounded_and_explainable():
    resolver = PronunciationResolver()
    stream = resolver.phrase_streams("white shoes", max_streams=1)[0]
    phonemes = tuple(p for hyp in stream for p in hyp.phonemes)
    variants = transformed_streams(phonemes, max_transformations=1, max_variants=50)
    assert len(variants) <= 50
    assert all(len(ops) <= 1 for _seq, ops, _cost in variants)
    assert any("affricate" in op for _seq, ops, _cost in variants for op in ops)


def test_search_does_not_materialize_huge_candidate_lists(searcher):
    output = searcher.search("a name", mode="exact", max_results=5)
    assert len(output["results"]) <= 5
    assert output["result_count"] <= 5


def test_boundary_classification_distinguishes_respelling_from_seam_movement(searcher):
    exact = searcher.search("why choose", mode="exact", max_results=20)
    exact_found = readings(exact)
    assert exact_found[("why", "chews")]["boundary_relation"] == "homophone_respelling"

    connected = searcher.search("white shoes", mode="connected-speech", max_results=30)
    connected_found = readings(connected)
    assert connected_found[("why", "choose")]["boundary_relation"] == "resegmented"


def test_explicit_empty_transformation_list_disables_all_rules():
    variants = transformed_streams(("W", "AY", "T", "SH", "UW", "Z"), enabled=[], max_transformations=2)
    assert variants == [((("W", "AY", "T", "SH", "UW", "Z")), (), 0.0)]
