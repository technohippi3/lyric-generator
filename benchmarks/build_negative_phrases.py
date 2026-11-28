"""Build automatic common-phrase negative controls from a general corpus."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from nltk.corpus import brown
from wordfreq import top_n_list


def main():
    common = set(top_n_list("en", 5000))
    counts = {2: Counter(), 3: Counter(), 4: Counter()}
    for sentence in brown.sents():
        words = [w.lower() for w in sentence]
        for size in counts:
            for i in range(len(words) - size + 1):
                part = words[i : i + size]
                if all(re.fullmatch(r"[a-z]+", w) and w in common for w in part):
                    counts[size][" ".join(part)] += 1
    rows = []
    for size, counter in counts.items():
        for text, count in counter.most_common(100):
            if len(set(text.split())) == size:
                rows.append({"text": text, "notes": f"automatic brown frequency {count}; length {size}"})
    payload = {"metadata": {"name": "automatic common-phrase negative controls", "source": "Brown corpus lower-case high-frequency n-grams", "count": len(rows)}, "negative_controls": rows[:300]}
    Path("benchmarks/fixtures/negative_phrases_auto.json").write_text(json.dumps(payload, indent=2) + "\n")
    print('written', len(payload['negative_controls']))


if __name__ == "__main__":
    main()
