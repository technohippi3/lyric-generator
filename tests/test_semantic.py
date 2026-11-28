from lyric_engine.semantic import DomainInventory, find_bridges_from_inventories


def inventory(name, terms):
    inv = DomainInventory(name)
    for term, score in terms.items():
        inv.add(term, score, "test", [])
    return inv


def test_exact_homophone_bridge():
    a = inventory("a", {"knight": 1.0})
    b = inventory("b", {"night": 1.0})
    result = find_bridges_from_inventories(a, b)
    assert any(item["type"] == "homophone" and item["left_anchor"] == "knight" and item["right_anchor"] == "night" for item in result["results"])


def test_polysemy_bridge():
    a = inventory("a", {"fork": 1.0})
    b = inventory("b", {"fork": 0.8})
    result = find_bridges_from_inventories(a, b)
    assert result["results"][0]["type"] == "polysemy"
    assert result["results"][0]["bridge"] == "fork"


def test_feature_weighted_one_edit_distance():
    from lyric_engine.phoneme import one_edit_distance

    substitution = one_edit_distance(("N", "AA", "T", "IY"), ("N", "AO", "T", "IY"))
    insertion = one_edit_distance(("M", "UW"), ("M", "UW", "D"))
    multi = one_edit_distance(("K", "AE", "T"), ("K", "AE", "T", "S", "P"))
    assert substitution is not None and substitution[0] < 0.3 and substitution[1].startswith("substitution")
    assert insertion is not None and insertion[0] == 0.55 and insertion[1].startswith("insertion")
    assert multi is None


def test_all_caps_acronym_is_spelled_letter_by_letter():
    from lyric_engine.g2p import pronounce_word

    assert pronounce_word("GPU") == ("JH", "IY1", "P", "IY1", "Y", "UW1")
