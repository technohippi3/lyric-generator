# Dependency and data licence manifest

This project currently has no mandatory runtime Python package dependencies. The development extra uses `pytest` for tests.

## Vendored core data

`src/lyric_engine/data/cmudict.dict` is an upstream CMUdict snapshot at commit `74790861f652b15e4ac49015a90074ad62a27690`. Its licence is retained in `src/lyric_engine/data/CMUDICT_LICENSE`, and machine-readable provenance is in `src/lyric_engine/data/PROVENANCE.json`. The licence is permissive but requires preservation of the copyright, conditions and disclaimer. The upstream file explicitly treats dictionary contents as source code for redistribution purposes.

## Optional experimental resources

The `wordfreq` package may be installed manually for ranking experiments; version 3.1.1 was used for the recorded benchmark. Its code licence and embedded data licences are not identical: embedded frequency data includes attribution-bearing and share-alike sources, and the data has not been updated recently enough to serve as a contemporary slang authority. It is therefore optional, non-vendored and not required by the core runtime or tests.

The compact processed Google Books n-gram CSVs used during development were downloaded externally rather than vendored. The underlying Google Books n-gram data is attribution-bearing, and the licence status of the convenience repository that repackages those counts was not treated as sufficient for redistribution. Use the source data only after independent licence review and attribution.

No SCOWL, WordNet, Wiktionary, ConceptNet, OpenSubtitles, lyric corpus, pun dataset or crossword dataset has been vendored.

## Optional language-model reranking

`benchmarks/lm_rerank_benchmark.py` can use `distilgpt2` through `transformers` and `torch`, but none of these packages or model weights are required by the core library, vendored, or used in the test suite. The model card declares Apache 2.0 terms for the distilled weights; `transformers` is Apache 2.0 and PyTorch uses a BSD-style licence. The training corpus is not distributed with the weights, so this remains an evaluation adapter rather than a redistributable language resource. Any other small causal model must have both code licence and weight licence reviewed before use.

## External evaluation fixture

`benchmarks/fixtures/oronym_pairs_62_external.json` is a transcription of short phrase-pair facts from the external oronym evaluation lead. Its upstream redistribution terms are unresolved. It is therefore treated as an evaluation lead and provenance record, not as cleared redistributable core data. Do not copy the source article's annotations or longer sentence material into the project.

## Optional G2P fallback

`g2p-en` 2.1.0 (Apache license) is an optional dependency in the `semantic` extra. When installed, out-of-vocabulary tokens fall back to its bundled neural model, a small NumPy checkpoint (`checkpoint20.npz`) distributed inside the package itself. Its dependency chain is `numpy`, `nltk`, `inflect` and `distance`; with NumPy 2 the package needs the `numpy<2` pin declared in the extra. At runtime it also reads NLTK's `cmudict` corpus data, so reproduction requires `python -m nltk.downloader cmudict` in addition to the pip install. NLTK refuses data directories writable by other accounts; use a private download directory.

G2P predictions are marked with `provenance: "g2p-en"` and the `predicted-oov` transformation on every hypothesis, and song coverage output reports `g2p_active` and `g2p_predicted_tokens`, so an analysis produced with the fallback is distinguishable from one produced without it. Pass `use_g2p=False` to `PronunciationResolver` for strict lexicon-only behavior. The published LRCLIB probe numbers were produced with G2P enabled; CMU-only numbers differ and are in `benchmarks/results/tupac-lrclib-analysis-cmu.json`.

## Explicitly avoided dependency paths

Do not replace direct CMUdict ingestion with the GPL-licensed Python CMUdict wrapper. Do not add Unisyn-derived data to the core runtime. Do not copy regression tests or fixtures built from copyrighted lyrics.
