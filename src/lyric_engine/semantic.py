"""Semantic bridge discovery across two domains."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .lexicon import PronunciationLexicon
from .oronyms import OronymSearcher, transformed_streams
from .phoneme import strip_stress, one_edit_distance
from .pronunciation import normalize_word


@dataclass
class DomainInventory:
    name: str
    terms: dict[str, dict] = field(default_factory=dict)

    def add(self, term: str, score: float, relation: str, synsets: list[str]):
        term = term.replace("_", " ").lower()
        if not term or len(term.split()) > 3:
            return
        row = self.terms.setdefault(term, {"term": term, "score": 0.0, "relations": [], "synsets": set()})
        row["score"] = max(row["score"], score)
        row["relations"].append(relation)
        row["synsets"].update(synsets)


def expand_wordnet_domain(name: str, seeds: list[str], max_terms: int = 250) -> DomainInventory:
    from nltk.corpus import wordnet as wn

    inv = DomainInventory(name)
    for seed in seeds:
        seed_norm = normalize_word(seed).replace(" ", "_")
        # Keep the seed itself even when WordNet has no entry. This is essential
        # for contemporary jargon; provenance marks it as a direct seed rather
        # than a dictionary-attested domain expansion.
        inv.add(seed_norm, 0.92, "direct-seed", [])
        for seed_synset in wn.synsets(seed_norm):
            for lemma in seed_synset.lemma_names():
                inv.add(lemma, 1.0, "seed-sense", [seed_synset.name()])
            frontier = [(seed_synset, 0.72, "direct-synset")]
            for synset, score, relation in list(frontier):
                related = (
                    [(x, "hypernym") for x in synset.hypernyms()]
                    + [(x, "hyponym") for x in synset.hyponyms()[:12]]
                    + [(x, "also-see") for x in synset.also_sees()]
                    + [(x, "similar-to") for x in synset.similar_tos()]
                )
                for rel_synset, rel_name in related:
                    for lemma in rel_synset.lemma_names():
                        inv.add(lemma, score * 0.78, rel_name, [seed_synset.name(), rel_synset.name()])
            if len(inv.terms) >= max_terms:
                break
    inv.terms = dict(sorted(inv.terms.items(), key=lambda item: item[1]["score"], reverse=True)[:max_terms])
    return inv


def _phoneme_key(entry) -> tuple[str, ...]:
    return strip_stress(entry.phonemes)


def _term_pronunciations(terms, lexicon, max_variants=1):
    out = {}
    for term in terms:
        parts = [normalize_word(p) for p in term.split()]
        phones = []
        ok = True
        for part in parts:
            entries = lexicon.entries.get(part)
            if not entries:
                ok = False
                break
            phones.extend(_phoneme_key(entries[0]))
        if ok:
            out[term] = tuple(phones)
    return out




def _synset_name_lookup():
    from nltk.corpus import wordnet as wn
    return wn


def _hypernym_closure(synset, max_depth: int = 5):
    rows = [(synset.name(), 0)]
    frontier = [(synset, 0)]
    seen = {synset.name()}
    while frontier:
        current, depth = frontier.pop()
        if depth >= max_depth:
            continue
        for parent in current.hypernyms():
            if parent.name() in seen:
                continue
            seen.add(parent.name())
            rows.append((parent.name(), depth + 1))
            frontier.append((parent, depth + 1))
    return rows


def _domain_synset_scores(inv: DomainInventory) -> dict[str, float]:
    wn = _synset_name_lookup()
    scores: dict[str, float] = {}
    for row in inv.terms.values():
        for name in row.get("synsets", []):
            try:
                synset = wn.synset(name)
            except Exception:
                continue
            for ancestor, depth in _hypernym_closure(synset):
                scores[ancestor] = max(scores.get(ancestor, 0.0), row["score"] * (0.72 ** depth))
    return scores


def _candidate_anchor_score(lemma: str, domain_scores: dict[str, float], inv: DomainInventory) -> float:
    wn = _synset_name_lookup()
    norm = normalize_word(lemma.replace("_", " "))
    best = inv.terms.get(norm, {}).get("score", 0.0)
    for synset in wn.synsets(lemma.replace(" ", "_")):
        for ancestor, depth in _hypernym_closure(synset, max_depth=4):
            best = max(best, domain_scores.get(ancestor, 0.0) * (0.82 ** depth))
    return best


_POLYSEMY_INDEX_CACHE = {}


def _augment_lexicon_with_wordnet_g2p(lexicon) -> int:
    """Pronounce single-word WordNet lemmas missing from CMUdict when G2P is available."""
    from nltk.corpus import wordnet as wn
    from .g2p import g2p_available, g2p_entry

    if not g2p_available() or getattr(lexicon, "_wordnet_g2p_augmented", False):
        return 0
    import json
    import os
    from pathlib import Path
    from .lexicon import LexiconEntry

    cache_path = Path(os.environ.get("LYRIC_G2P_CACHE", "benchmarks/cache/wordnet-g2p.json"))
    cache = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    added = 0
    dirty = 0
    def write_cache():
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cache, separators=(",", ":")))
        temporary.replace(cache_path)

    for lemma in wn.all_lemma_names():
        if "_" in lemma or not lemma.isalpha() or len(lemma) < 2:
            continue
        word = normalize_word(lemma)
        if word in lexicon.entries:
            continue
        if word in cache:
            phones = tuple(cache[word])
        else:
            entry = g2p_entry(word)
            phones = entry.phonemes if entry is not None else ()
            cache[word] = list(phones)
            dirty += 1
            if dirty % 500 == 0:
                write_cache()
        if phones:
            lexicon.add_entry(LexiconEntry(word=word, phonemes=tuple(phones), variant=1, provenance="g2p-en", comment="predicted"))
            added += 1
    if dirty or not cache_path.exists():
        write_cache()
    lexicon._wordnet_g2p_augmented = True
    return added


def _polysemy_candidate_index(lexicon):
    key = id(lexicon)
    if key in _POLYSEMY_INDEX_CACHE:
        return _POLYSEMY_INDEX_CACHE[key]
    from nltk.corpus import wordnet as wn
    _augment_lexicon_with_wordnet_g2p(lexicon)
    rows = []
    for word in lexicon.entries:
        if len(word) < 3:
            continue
        lemma = word.replace(" ", "_")
        synsets = wn.synsets(lemma)
        closure = {}
        for synset in synsets[:8]:
            for ancestor, depth in _hypernym_closure(synset, max_depth=4):
                closure[ancestor] = min(closure.get(ancestor, 99), depth)
        rows.append((word, len(synsets), closure))
    _POLYSEMY_INDEX_CACHE[key] = rows
    return rows


def add_global_polysemy_candidates(a: DomainInventory, b: DomainInventory, bridges: list[dict], lexicon, max_candidates: int = 300) -> int:
    """Generate polysemy candidates outside the expanded inventories.

    Inventory intersections alone can never recover a benchmark answer that was
    correctly stripped from the seeds. This scans pronounceable WordNet lemmas
    and anchors each one independently against the two domain representations.
    """
    from nltk.corpus import wordnet as wn

    scores_a = _domain_synset_scores(a)
    scores_b = _domain_synset_scores(b)
    candidates = []
    existing = {item.get("bridge") for item in bridges if item.get("type") == "polysemy"}
    for word, sense_count, closure in _polysemy_candidate_index(lexicon):
        if word in existing or sense_count < 2:
            continue
        sem_a = a.terms.get(word, {}).get("score", 0.0)
        sem_b = b.terms.get(word, {}).get("score", 0.0)
        for ancestor, depth in closure.items():
            if ancestor in scores_a:
                sem_a = max(sem_a, scores_a[ancestor] * (0.82 ** depth))
            if ancestor in scores_b:
                sem_b = max(sem_b, scores_b[ancestor] * (0.82 ** depth))
        if sem_a < 0.12 or sem_b < 0.12:
            continue
        candidates.append((min(sem_a, sem_b), sem_a, sem_b, word, sense_count))
    candidates.sort(reverse=True)
    for _support, sem_a, sem_b, word, sense_count in candidates[:max_candidates]:
        bridges.append({
            "type": "polysemy",
            "bridge": word,
            "left_anchor": word,
            "right_anchor": word,
            "semantic_a": round(sem_a, 6),
            "semantic_b": round(sem_b, 6),
            "phonetic_cost": 0.0,
            "distinct_synsets": sense_count,
            "generation": "global-wordnet-candidate",
        })
    return len(candidates)


def add_global_homophone_candidates(a: DomainInventory, b: DomainInventory, bridges: list[dict], lexicon, max_candidates: int = 300) -> int:
    """Score exact pronunciation collisions outside the seed inventories."""
    scores_a = _domain_synset_scores(a)
    scores_b = _domain_synset_scores(b)
    closures = {word: closure for word, _sense_count, closure in _polysemy_candidate_index(lexicon)}

    def anchor(word, scores, inv):
        best = inv.terms.get(word, {}).get("score", 0.0)
        for ancestor, depth in closures.get(word, {}).items():
            best = max(best, scores.get(ancestor, 0.0) * (0.82 ** depth))
        return best

    groups = defaultdict(list)
    for word, entries in lexicon.entries.items():
        if entries and word in closures:
            groups[strip_stress(entries[0].phonemes)].append(word)
    candidates = []
    existing = {(item.get("left_anchor"), item.get("right_anchor")) for item in bridges if item.get("type") == "homophone"}
    for words in groups.values():
        if len(words) < 2:
            continue
        for i, left in enumerate(sorted(words)):
            for right in sorted(words)[i + 1 :]:
                if (left, right) in existing or (right, left) in existing:
                    continue
                sem_left_a, sem_left_b = anchor(left, scores_a, a), anchor(left, scores_b, b)
                sem_right_a, sem_right_b = anchor(right, scores_a, a), anchor(right, scores_b, b)
                orientations = [
                    (min(sem_left_a, sem_right_b), sem_left_a, sem_right_b, left, right),
                    (min(sem_right_a, sem_left_b), sem_right_a, sem_left_b, right, left),
                ]
                support, sem_a, sem_b, left_anchor, right_anchor = max(orientations)
                if support >= 0.12:
                    candidates.append((support, sem_a, sem_b, left_anchor, right_anchor))
    candidates.sort(reverse=True)
    for _support, sem_a, sem_b, left_anchor, right_anchor in candidates[:max_candidates]:
        bridges.append({"type": "homophone", "bridge": f"{left_anchor} / {right_anchor}", "left_anchor": left_anchor, "right_anchor": right_anchor, "semantic_a": round(sem_a, 6), "semantic_b": round(sem_b, 6), "phonetic_cost": 0.0, "generation": "global-phonetic-candidate"})
    return len(candidates)


def add_global_near_homophone_candidates(
    a: DomainInventory,
    b: DomainInventory,
    bridges: list[dict],
    lexicon,
    max_candidates: int = 300,
    edit_threshold: float = 0.85,
    semantic_threshold: float = 0.12,
    pool_limit: int = 1600,
) -> int:
    """Generate single-word near-homophones with feature-weighted one-edit distance.

    This is deliberately separate from resegmentation rules. Vowel substitution
    is acceptable inside a single lexical candidate but far too permissive when
    applied to every seam in a phrase.
    """
    scores_a = _domain_synset_scores(a)
    scores_b = _domain_synset_scores(b)
    semantic = {}
    pronunciations = {}
    for word, _sense_count, closure in _polysemy_candidate_index(lexicon):
        entries = lexicon.entries.get(word)
        if not entries:
            continue
        sem_a = a.terms.get(word, {}).get("score", 0.0)
        sem_b = b.terms.get(word, {}).get("score", 0.0)
        for ancestor, depth in closure.items():
            if ancestor in scores_a:
                sem_a = max(sem_a, scores_a[ancestor] * (0.82 ** depth))
            if ancestor in scores_b:
                sem_b = max(sem_b, scores_b[ancestor] * (0.82 ** depth))
        if max(sem_a, sem_b) >= semantic_threshold:
            semantic[word] = (sem_a, sem_b)
            pronunciations[word] = strip_stress(entries[0].phonemes)

    pool = sorted(semantic, key=lambda word: max(semantic[word]), reverse=True)[:pool_limit]
    deletion_index = defaultdict(list)
    for word in pool:
        seq = pronunciations[word]
        keys = {seq}
        for i in range(len(seq)):
            keys.add(seq[:i] + seq[i + 1 :])
        for key in keys:
            deletion_index[key].append(word)

    pairs = {}
    for left in pool:
        seq = pronunciations[left]
        keys = {seq}
        for i in range(len(seq)):
            keys.add(seq[:i] + seq[i + 1 :])
        for key in keys:
            for right in deletion_index.get(key, ()):
                if right <= left:
                    continue
                edit = one_edit_distance(seq, pronunciations[right])
                if edit is None or edit[0] == 0.0 or edit[0] > edit_threshold:
                    continue
                pair_key = (left, right)
                if pair_key not in pairs or edit[0] < pairs[pair_key][0]:
                    pairs[pair_key] = edit

    candidates = []
    for (left, right), (cost, operation) in pairs.items():
        sem_left_a, sem_left_b = semantic[left]
        sem_right_a, sem_right_b = semantic[right]
        orientations = [
            (min(sem_left_a, sem_right_b), sem_left_a, sem_right_b, left, right),
            (min(sem_right_a, sem_left_b), sem_right_a, sem_left_b, right, left),
        ]
        support, sem_a, sem_b, left_anchor, right_anchor = max(orientations)
        if support >= semantic_threshold:
            candidates.append((support - 0.18 * cost, support, sem_a, sem_b, left_anchor, right_anchor, cost, operation))
    candidates.sort(reverse=True)
    for _ranking, _support, sem_a, sem_b, left_anchor, right_anchor, cost, operation in candidates[:max_candidates]:
        bridges.append({"type": "near-homophone", "bridge": f"{left_anchor} / {right_anchor}", "left_anchor": left_anchor, "right_anchor": right_anchor, "semantic_a": round(sem_a, 6), "semantic_b": round(sem_b, 6), "phonetic_cost": round(cost, 6), "transformations": [operation], "confidence": "feature-edit", "generation": "global-word-edit-candidate"})
    return len(candidates)


def find_bridges_from_inventories(a: DomainInventory, b: DomainInventory, lexicon=None, include_resegmentation: bool = False, max_results: int = 50) -> dict:
    lexicon = lexicon or PronunciationLexicon.default()
    bridges = []

    # Polysemy: surface forms anchored on both sides. Distinctness is exposed
    # as the number of distinct participating synsets; full definition distance
    # is intentionally not collapsed into the score.
    for term in sorted(set(a.terms) & set(b.terms)):
        left, right = a.terms[term], b.terms[term]
        bridges.append({
            "type": "polysemy",
            "bridge": term,
            "left_anchor": term,
            "right_anchor": term,
            "semantic_a": left["score"],
            "semantic_b": right["score"],
            "phonetic_cost": 0.0,
            "distinct_synsets": len(left["synsets"] | right["synsets"]),
        })

    has_synset_evidence = any(row.get("synsets") for inv in (a, b) for row in inv.terms.values())
    if has_synset_evidence:
        global_polysemy_count = add_global_polysemy_candidates(a, b, bridges, lexicon)
        global_homophone_count = add_global_homophone_candidates(a, b, bridges, lexicon)
        global_near_homophone_count = add_global_near_homophone_candidates(a, b, bridges, lexicon)
    else:
        global_polysemy_count = 0
        global_homophone_count = 0
        global_near_homophone_count = 0

    # Exact and bounded connected-speech sound collisions. High-precision rules
    # only; vowel-changing rules are deliberately excluded.
    allowed = ("affricate-seam", "flapping", "voicing")
    ap = _term_pronunciations(a.terms, lexicon)
    bp = _term_pronunciations(b.terms, lexicon)

    exact_index = defaultdict(list)
    for side, mapping in (("a", ap), ("b", bp)):
        for term, phones in mapping.items():
            exact_index[phones].append((side, term, 0.0, ()))
    for phones, rows in exact_index.items():
        for left in [x for x in rows if x[0] == "a"]:
            for right in [x for x in rows if x[0] == "b"]:
                if left[1] != right[1]:
                    bridges.append({"type": "homophone", "bridge": f"{left[1]} / {right[1]}", "left_anchor": left[1], "right_anchor": right[1], "semantic_a": a.terms[left[1]]["score"], "semantic_b": b.terms[right[1]]["score"], "phonetic_cost": 0.0})

    variant_index = defaultdict(list)
    for side, mapping in (("a", ap), ("b", bp)):
        for term, phones in mapping.items():
            for variant, ops, cost in transformed_streams(phones, enabled=allowed, max_transformations=1, max_variants=30):
                variant_index[variant].append((side, term, cost, ops))
    seen = set()
    for variant, rows in variant_index.items():
        for left in [x for x in rows if x[0] == "a"]:
            for right in [x for x in rows if x[0] == "b"]:
                if left[1] == right[1] or left[2] + right[2] == 0:
                    continue
                key = (left[1], right[1], tuple(sorted(left[3] + right[3])))
                if key in seen:
                    continue
                seen.add(key)
                cost = left[2] + right[2]
                confidence = "lower" if any(op.startswith(("flapping", "voicing")) for op in left[3] + right[3]) else "high"
                bridges.append({"type": "near-homophone", "bridge": f"{left[1]} / {right[1]}", "left_anchor": left[1], "right_anchor": right[1], "semantic_a": a.terms[left[1]]["score"], "semantic_b": b.terms[right[1]]["score"], "phonetic_cost": cost, "transformations": list(left[3] + right[3]), "confidence": confidence})

    # Resegmentation is intentionally conservative and off by default in the
    # first implementation because it dominates runtime and noise.
    resegmentation_count = 0
    if include_resegmentation:
        searcher = OronymSearcher(lexicon=lexicon)
        for side, source_inv, target_inv in (("a-to-b", a, b), ("b-to-a", b, a)):
            anchors = sorted(source_inv.terms, key=lambda t: source_inv.terms[t]["score"], reverse=True)[:20]
            for anchor in anchors:
                if len(anchor.split()) < 2:
                    continue
                output = searcher.search(anchor, mode="connected-speech", transformations=list(allowed), max_results=12, max_transformations=1)
                for item in output["results"]:
                    overlap = [w for w in item["words"] if w in target_inv.terms]
                    if overlap and item["reading"] != anchor:
                        bridges.append({"type": "resegmentation", "direction": side, "bridge": f"{anchor} / {item['reading']}", "left_anchor": anchor if side == "a-to-b" else item["reading"], "right_anchor": item["reading"] if side == "a-to-b" else anchor, "semantic_a": a.terms.get(anchor, a.terms.get(item["reading"], {"score": 0}))["score"], "semantic_b": b.terms.get(item["reading"], b.terms.get(anchor, {"score": 0}))["score"], "phonetic_cost": item["transformation_cost"], "transformations": item["transformations"], "overlap_terms": overlap})
                        resegmentation_count += 1

    for item in bridges:
        item["score"] = round(0.42 * item.get("semantic_a", 0) + 0.42 * item.get("semantic_b", 0) + 0.16 * max(0.0, 1.0 - item.get("phonetic_cost", 0.0)), 6)
    bridges.sort(key=lambda item: (item["score"], -item.get("phonetic_cost", 0)), reverse=True)
    return {"domain_a": {"name": a.name, "term_count": len(a.terms)}, "domain_b": {"name": b.name, "term_count": len(b.terms)}, "result_count": min(max_results, len(bridges)), "raw_bridge_count": len(bridges), "results": bridges[:max_results], "global_polysemy_candidate_count": global_polysemy_count, "global_homophone_candidate_count": global_homophone_count, "global_near_homophone_candidate_count": global_near_homophone_count, "resegmentation_enabled": include_resegmentation, "resegmentation_candidate_count": resegmentation_count}


def find_domain_bridges(seeds_a: list[str], seeds_b: list[str], max_terms_per_domain: int = 250, include_resegmentation: bool = False, max_results: int = 50) -> dict:
    a = expand_wordnet_domain(" / ".join(seeds_a), seeds_a, max_terms_per_domain)
    b = expand_wordnet_domain(" / ".join(seeds_b), seeds_b, max_terms_per_domain)
    result = find_bridges_from_inventories(a, b, include_resegmentation=include_resegmentation, max_results=max_results)
    result["seeds_a"] = seeds_a
    result["seeds_b"] = seeds_b
    return result
