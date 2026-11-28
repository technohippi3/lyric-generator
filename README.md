# Lyric Engine

A Python library and command-line tool for deterministic phonetic analysis of English lyrics. The current implementation covers milestone 1: direct CMUdict pronunciation ingestion, pronunciation hypotheses, interpretable phonetic alignment, rhyme scoring, deterministic rhyme retrieval, exact and connected-speech oronym segmentation, and basic verse rhyme analysis.

The library deliberately does not require an LLM, external API service, database, frontend or model training infrastructure.

## Installation and tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
```

The optional `wordfreq` package can improve lexical-commonness ranking during experiments, but it is not a runtime dependency and is not required by the tests. The recorded benchmark used version 3.1.1. Review its embedded data licences before using it in a distributed product.

The optional `semantic` extra adds NLTK and `g2p-en`. With `g2p-en` importable, out-of-vocabulary words receive neural pronunciation predictions marked as `g2p-en` provenance, so analyzer output depends on whether the extra is installed. The published LRCLIB probe numbers require it:

```bash
.venv/bin/pip install -e '.[semantic]'
mkdir -p ~/.local/share/nltkdata
NLTK_DATA=~/.local/share/nltkdata .venv/bin/python -m nltk.downloader -d ~/.local/share/nltkdata cmudict
```

NLTK refuses data directories writable by other accounts, so download into a private directory. Pass `use_g2p=False` to `PronunciationResolver` for strict lexicon-only output.

## Command-line examples

```bash
lyric-engine pronounce "ice cream" --pretty
lyric-engine compare-sounds "cat" "bat" --pretty
lyric-engine compare-rhyme "orange" "door hinge" --pretty
lyric-engine find-rhymes "ability" --max-results 10 --pretty
lyric-engine soundalikes "ice cream" --mode exact --max-results 10 --pretty
lyric-engine soundalikes "white shoes" --mode connected-speech --max-results 10 --pretty
lyric-engine analyze-rhymes lyrics.txt --pretty
lyric-engine analyze-song lyrics.txt --pretty
```

Every command emits structured JSON. Pronunciation output preserves token offsets, stress-marked ARPAbet phonemes, inferred syllable boundaries, alternative hypotheses, provenance and any repair transformations.

## Python example

```python
from lyric_engine import compare_rhyme, find_rhymes, find_soundalikes, pronounce

print(pronounce("runnin through"))
print(compare_rhyme("orange", "door hinge")["best"])
print(find_rhymes("cat", {"max_results": 10}))
print(find_soundalikes("ice cream", {"mode": "exact", "max_results": 10}))
```


## Song analysis output

`analyze-song` emits `song-analysis-v1`: pronunciation and rhyme evidence, corpus-unscaled craft dimensions, coverage/confidence metadata, and ranked `top_findings` suitable for visual annotation. Current dimensions include end-rhyme density and participation, multisyllabic correspondence width, separate sound-texture density, provisional slant control, morphological-echo cheapness and lyric-only metrical consistency. Internal-rhyme density is reported with status `not_ready`: measured against the labeled fixture its precision is too low for use, internal-rhyme clusters are excluded from `top_findings`, and the raw internal evidence remains in the output for inspection only. Percentiles are intentionally null until a reference corpus is analyzed. These are technical measurements, not artistic quality ratings.

Rhyme classification is vowel-led, because the vowel is the rhyme in this genre: coda consonants modulate how clean a rhyme is, but performer rhymes routinely mismatch or drop codas (`take / gate`, `sun / come`, `do / crews`) while not tolerating vowel mismatches. A pair classifies as `slant` when the anchor vowel is close and at least one support mechanism holds: the vowel is essentially identical, the consonant frame reinforces a near vowel (`the rent / the wind`), or the vowel melody of the whole tail matches across multiple syllables (`elementary / misery`). Assonance and consonance are reported as sound texture, not rhyme. These boundaries are tuned and tested against `benchmarks/fixtures/rhyme_labels.json`, a blind-labeled fixture of 175 corpus pairs evaluated by `benchmarks/rhyme_fixture_eval.py`; use its `--split` flag when tuning so holdout failures are not inspected.

Metric definitions matter and are exposed in each dimension's `unit` field. End-rhyme and internal-rhyme density use greedy non-overlapping line matching, so a chain of four lines rhyming with each other contributes at most two links rather than six pairwise events; raw pairwise counts remain in `raw_pair_events`. Multisyllabic measurement is mean correspondence width in vowel nuclei, counted backward from the end of the full span, so a feminine ending such as `thievin / grieving` scores 2 while a longer compound such as `makin changes / distant strangers` scores 4. Exact-duplicate lines (repeated hooks) are excluded from pair generation after their first occurrence and reported as `duplicate_lines_excluded`. End scoring anchors at the final stressed vowel; phrase-level accent is not represented, so performed stress choices that differ from lexical stress are invisible.

`benchmarks/lrclib_corpus_probe.py` is an experimental network-backed probe used to analyze a small LRCLIB corpus without storing full lyrics in the repository. See `benchmarks/results/tupac-lrclib-analysis-g2p.json` for the current 14-song probe output.

## Benchmarks

There are two oronym fixtures. `benchmarks/fixtures/oronym_pairs.json` is the compact development fixture used while implementing the initial transformations. `benchmarks/fixtures/oronym_pairs_62_external.json` is a larger external evaluation lead transcribed as short phrase-pair facts; its redistribution terms are unresolved, so it is not cleared core data.

Run the compact fixture and the external lead with:

```bash
.venv/bin/pip install wordfreq==3.1.1  # optional experiment dependency
.venv/bin/python benchmarks/oronym_benchmark.py \
  --output benchmarks/results/oronym-benchmark-v2.json
.venv/bin/python benchmarks/oronym_benchmark.py \
  benchmarks/fixtures/oronym_pairs_62_external.json \
  --output benchmarks/results/oronym-62-v2.json
```

Use `--no-connected` for the transformation-off control. The benchmark reports exact and connected-speech cases separately, both directions of every pair, recall at 10, mean reciprocal rank at 10, raw and grouped candidate counts, false-positive resegmentations in the top 10, negative controls, lexicon coverage exclusions and query latency after lexicon initialization.

Candidates are grouped by segmentation and homophone class before scoring. One group can contain many orthographic spellings, and a gold answer is credited if any member of the group matches. Strictly seam-moving readings are ranked before seam-preserving respellings. Boundary classification is transformation-aware: a merged phoneme produced across an input word seam counts as seam movement even when the resulting lengths happen to align numerically.

In the recorded external-lead run, exact cases reached recall at 10 of 1.0 over 100 scored directional cases. Connected-speech cases reached recall at 10 of 0.45 over 20 scored directional cases. Four additional directional cases were excluded because the lexicon did not cover `reeps` or `paunch`. The transformation-off control had recall at 10 of 0.0 on those connected cases. These numbers are a baseline, not evidence that the connected-speech problem is solved. The benchmark was rerun after the vowel-distance retune used in rhyme scoring; oronym figures were unchanged, since connected-speech transformation costs are dominated by consonant and resegmentation operations rather than vowel substitution distances.

`benchmarks/lm_rerank_benchmark.py` contains an optional causal-language-model reranking experiment. It is deliberately outside the deterministic core and requires manually installing `torch` and `transformers`. In the recorded `distilgpt2` comparison, reranking did not improve recall and reduced MRR; details are in `benchmarks/results/oronym-62-lm-rerank.json` and `docs/milestone-1-failures.md`.

## Scope and known limits

CMUdict records citation-form lexical stress but not authoritative syllable boundaries. Syllable boundaries returned here are inferred by a legal-onset approximation and should be treated as calculated hypotheses, not dictionary facts.

Written input does not determine performed stress, rhythm or flow. The analyzer reports lexical stress and phonetic structure only.

The rhyme scorer is deterministic and explainable, but it is not yet calibrated against a large human-labelled rhyme corpus. Perfect and multisyllabic exact-tail matches are reliable. Slant-rhyme thresholds are provisional and require fixture-driven validation.

Exact resegmentation is effective for short phrases. Connected-speech resegmentation is intentionally bounded and currently uses equivalence operations for both natural processes and their inverse matching directions. These operations are search evidence, not claims about what a speaker actually produced.

The ranking problem remains harder than exact retrieval. Technically valid but meaningless segmentations still crowd results, especially for longer inputs. In the external-lead connected cases the searcher produced about 765 raw readings and 67.5 grouped readings per query on average, with about 8.8 false-positive resegmentations in the average top 10. Negative controls show the same flood: `semantic analysis` produces hundreds of connected-speech groups despite having no known oronym in the fixture.

The bootstrap fluency model is intentionally small and transparent. It is suitable for tests and development, not production ranking.

Rhyme search currently operates over single lexicon entries. Phrase-query scoring works, but the searchable index does not yet contain a research-scale inventory of idioms, named entities or multiword expressions.

## Licensing posture

The core runtime has no mandatory third-party Python dependencies. Upstream CMUdict is vendored directly with its BSD-style licence and pinned provenance in `src/lyric_engine/data/PROVENANCE.json`.

Optional frequency and evaluation resources are not vendored. See `DEPENDENCIES.md` before adding them to a distributed artifact.
