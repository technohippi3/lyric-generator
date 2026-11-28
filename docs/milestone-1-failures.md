# Milestone 1.5 evaluation notes

The compact 15-pair fixture is a development fixture, not a clean validation set. Several transformation rules were originally implemented while looking at those examples, so its 0.9667 overall recall at 10 should not be read as generalisation evidence. It remains useful as a regression check.

The larger external fixture contains 62 phrase pairs evaluated in both directions. Four directional cases are excluded because CMUdict does not cover `reeps` or `paunch`; 120 directional cases are scored. The fixture is a transcription of short phrase-pair facts from an external evaluation lead whose redistribution terms are unresolved. It is not cleared redistributable core data, and the source page describes itself as machine-written.

In the recorded deterministic baseline, exact cases reach recall at 10 of 1.0 with MRR 0.9 over 100 directional cases. Connected-speech cases reach recall at 10 of 0.45 with MRR 0.2917 over 20 directional cases. The transformation-off control reaches 0.0 recall on those connected cases. This establishes that the transformations are doing real work, but also that the connected-speech implementation is incomplete.

## Candidate flood

Grouping orthographic homophone spellings reduces the result surface substantially, but does not solve ranking. External-fixture exact cases average 26.3 raw readings and 3.2 groups per query. Connected cases average 764.8 raw readings and 67.5 groups per query. The average connected-speech top 10 contains about 8.8 false-positive resegmentations because most queries have at most one intended answer.

Negative controls make the flood explicit. `the quick brown fox` produces 4 connected resegmented groups. `machine learning model` produces 634. `constant velocity` produces 48. `purple keyboard` produces 70. `semantic analysis` produces 729. These are not discoveries; they are the cost of bounded but still permissive connected-speech enumeration.

## Boundary classification

Seam-aware grouping is now transformation-aware. Orthographic homophone spellings are grouped when they preserve the input segmentation, while a merger such as affricate collapse across an input word seam is classified as seam movement even if a secondary pronunciation makes the output lengths numerically align. For example, `why chews` is a homophone respelling of `why choose` under exact matching, but a resegmented derivation of `white shoes` when the affricate is formed across the original seam.

This classification is still approximate after multiple insertion or deletion operations because transformation labels do not yet carry complete phoneme-level provenance. The next kernel improvement should track input spans through each transformation rather than inferring seam movement from operation positions.

## Connected-speech misses

The remaining connected-speech misses were separated into ranking failures and transformation-coverage failures using `benchmarks/results/oronym-62-miss-coverage.json`.

`bee feeder` to `beef eater`, `homemaker` to `hoe-maker`, and `hoe-maker` to `homemaker` are generated but ranked too low. Their target groups appear around ranks 29, 23 and 34 in a deep probe. These are ranking and candidate-flood failures, not missing transformations.

The other connected misses are transformation-coverage failures under the current rule set. `catch ooze` to `cat chews` requires an affricate interpretation involving a separately realised stop rather than the implemented simple `T SH` collapse. `new direction` to `nude erection` involves vowel and rhotic syllabification differences. `standards-based` to `standard-spaced` involves a cluster and seam interaction beyond one simple voicing substitution. `tour an` to `two ran` requires pre-rhotic vowel equivalence. `twenty six ones` to `twenty sick swans` requires a vowel-quality equivalence that the current reduction rules do not cover.

These cases should not be fixed by pair-specific rules. They need independently motivated transformations with explicit scope and cost, and a fresh evaluation split if the current fixture is used for development.

## Ranking and fluency

Unigram frequency is not a sufficient fluency model. It overvalues short common function words and cannot distinguish ordinary syntax from concatenated fragments. Sparse book bigrams help a few transitions but lack coverage for ordinary conversational and domain-specific phrases.

The optional causal-language-model reranking experiment is implemented in `benchmarks/lm_rerank_benchmark.py`. It is outside the deterministic core and requires manually installed model dependencies. The aligned comparison used the same deterministic candidate pool and frequency configuration as the canonical benchmark. At an LM weight of 0.5, recall at 10 stayed at 0.9083 overall and 0.45 on connected cases, but MRR fell from 0.7986 to 0.7442 overall and from 0.2917 to 0.2113 on connected cases. At weights 0.7 and 1.0, connected recall fell to 0.35 and 0.2. The small model improved a few individual orderings, such as `cat chews` to `catch ooze` and `two lips` to `tulips`, but it more often preferred fluent wrong fragments and demoted correct seam-moving readings. It cannot recover the cases that are never generated. The full result is in `benchmarks/results/oronym-62-lm-rerank.json`.

## Rhyme scoring

Rhyme detection is reliable for exact stress-stripped tails, including multisyllabic tails, but slant-rhyme scores are uncalibrated. Secondary stress in CMUdict is noisy, so primary stress is preferred when choosing rhyme anchors. This avoids the worst false rhyme families but can miss performance-intentional secondary-stress rhymes.

Rhyme index rows now expose `shared_orthographic_suffix` and `morphological_echo` as evidence fields. These are shallow suffix heuristics, not morphological analysis. They are intended to make cheap suffix echoes visible rather than suppress them.

The planned human-labelled slant-rhyme fixture has not been built. It needs labels from someone other than the rule author before thresholds can be treated as calibrated.

## Pronunciation structure

The syllable-boundary inference is a legal-onset approximation. It is useful for counts and display but should not be exposed as authoritative phonological structure. Written input does not determine performed stress, rhythm or flow.

## Rule cost-benefit and abstention evidence

`benchmarks/rule_cost_benefit.py` now measures each transformation in isolation. The result is in `benchmarks/results/oronym-rule-cost-benefit.json`. Affricate-seam recovery is the clearest benefit: it recovers four directional cases while adding almost no negative-control flood beyond exact search. Flapping and voicing each recover two directions but increase negative-control resegmentations. Vowel-unreduction is the worst current trade-off, recovering one direction while producing a mean of 69 negative-control resegmented groups. Gemination, h-insertion and yod-coalescence have no solo recoveries in this fixture and substantial or little measured benefit. These are solo-rule measurements, not interaction-aware ablations, but they are sufficient to justify using only high-precision rules for semantic bridge discovery.

The existing top-group `score` is not calibrated enough for abstention. At a threshold of 0.2 it rejects all five negative controls, but also rejects 50 of 86 correct top-ranked positive answers. This exposes a length/normalization problem rather than providing a usable operating point. Abstention therefore remains open; the benchmark now records top-candidate cost, score and transformation cost so a proper calibration set can be built.

`benchmarks/phrasehood_benchmark.py` compares cheap fewest/commonest-word reranking profiles. On the now development-contaminated 62-pair set, the fewest-words profile raises overall recall at 10 from 0.9083 to 0.9167 and connected recall from 0.45 to 0.5, with MRR improving from 0.7986 to 0.8625 overall and from 0.2917 to 0.425 on connected cases. This is promising but cannot be claimed as held-out evidence. It should be treated as the baseline to carry into a fresh validation set, not as a validated improvement.
