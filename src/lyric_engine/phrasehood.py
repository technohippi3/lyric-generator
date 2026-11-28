"""Frozen lightweight phrase-hood reranking configuration."""

PHRASEHOOD_V1 = {
    "name": "phrasehood-v1",
    "fluency": 0.45,
    "words": 0.80,
    "transform": 1.20,
    "frozen_before_fresh_validation": True,
}


def phrasehood_cost(item: dict, config: dict = PHRASEHOOD_V1) -> float:
    return (
        config["fluency"] * item["fluency_cost"]
        + config["words"] * max(0, len(item["words"]) - 1)
        + config["transform"] * item["transformation_cost"]
    )
