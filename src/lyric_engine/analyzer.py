"""Basic deterministic verse rhyme analysis."""

from __future__ import annotations

import statistics

from .lexicon import PronunciationLexicon
from .phoneme import strip_stress
from .pronunciation import PronunciationResolver
from .rhyme import compare_rhyme, rhyme_tail, shared_orthographic_suffix


FUNCTION_WORDS = frozenset(
    "a an the and or but if then than that this these those i you he she it we they me him her us them "
    "my your his its our their to of in on for with at by from as is are was were be been being am "
    "do does did have has had will would can could shall should may might must not no".split()
)
def _trivial_inflectional_echo(a: str, b: str) -> bool:
    a, b = a.lower(), b.lower()
    if a == b:
        return True
    a_final = a.split()[-1] if a.split() else a
    b_final = b.split()[-1] if b.split() else b
    if len(a.split()) != len(b.split()) or len(a.split()) > 1:
        if a_final == b_final:
            return True
    for short, long in ((a, b), (b, a)):
        if long.startswith(short) and long[len(short):] in {"s", "'s", "es", "ed", "ing"}:
            return True
    return False


def _line_report(line: str, index: int, resolver: PronunciationResolver) -> dict:
    result = resolver.pronounce(line)
    tokens = []
    syllables = 0
    phonemes = []
    for token in result.tokens:
        hyp = token.hypotheses[0] if token.hypotheses else None
        count = hyp.syllable_count if hyp else 0
        syllables += count
        if hyp:
            phonemes.extend(hyp.phonemes)
        tokens.append(
            {
                "text": token.text,
                "normalized": token.normalized,
                "start": token.start,
                "end": token.end,
                "known": token.known,
                "syllables": count,
                "phonemes": list(hyp.phonemes) if hyp else [],
                "hypotheses": [
                    {
                        "phonemes": list(item.phonemes),
                        "provenance": item.provenance,
                        "transformations": list(item.transformations),
                    }
                    for item in token.hypotheses
                ],
            }
        )
    tail = rhyme_tail(tuple(phonemes)) if phonemes and tokens and tokens[-1]["known"] else None
    words = [token["normalized"] for token in tokens]
    return {
        "index": index,
        "text": line,
        "tokens": tokens,
        "words": words,
        "syllables": syllables,
        "phonemes": phonemes,
        "end_word": words[-1] if words else None,
        "end_tail": list(tail.phonemes) if tail else [],
        "end_tail_key": list(tail.key) if tail else [],
    }


def _rhyme_pair(a: dict, b: dict, scope: str) -> dict | None:
    comparison = compare_rhyme(a["phrase"], b["phrase"], anchor="last_stressed")
    best = comparison.get("best")
    if not best or best["classification"] == "none":
        return None
    if best["classification"] in {"assonance", "consonance"} and best["rhyme_strength"] < 0.55:
        return None
    suffix = shared_orthographic_suffix(a["span"], b["span"])
    trivial_echo = _trivial_inflectional_echo(a["span"], b["span"])
    return {
        "a": a,
        "b": b,
        "scope": scope,
        "classification": best["classification"],
        "rhyme_strength": best["rhyme_strength"],
        "vowel_correspondence": best["vowel_correspondence"],
        "consonant_correspondence": best["consonant_correspondence"],
        "stress_compatibility": best["stress_compatibility"],
        "nuclei_a": best.get("nuclei_a", 0),
        "nuclei_b": best.get("nuclei_b", 0),
        "novel_rhyme": best.get("novel_rhyme", True),
        "shared_orthographic_suffix": suffix,
        "morphological_echo": len(suffix) >= 4,
        "trivial_inflectional_echo": trivial_echo,
        "evidence_type": "calculated_observation",
    }


def analyze_rhymes(lyrics: str, resolver: PronunciationResolver | None = None, min_strength: float = 0.56, end_window: int | None = 8) -> dict:
    """Analyze line-end, multisyllabic and internal rhyme in plain-text lyrics.

    End-rhyme events are local by default because otherwise every occurrence of
    a common vowel anywhere in a song creates spurious long-range pairings.
    Exact-tail chains are still collected globally.
    """
    resolver = resolver or PronunciationResolver(PronunciationLexicon.default())
    raw_lines = [line.strip() for line in lyrics.splitlines()]
    lines = [_line_report(line, index, resolver) for index, line in enumerate(raw_lines) if line.strip()]

    end_units = []
    for line in lines:
        if line["end_word"]:
            end_units.append({"line": line["index"], "span": line["end_word"], "phrase": line["end_word"], "kind": "line_end"})
            if len(line["words"]) >= 2:
                phrase = " ".join(line["words"][-2:])
                end_units.append({"line": line["index"], "span": phrase, "phrase": phrase, "kind": "line_end_two_word"})

    rhyme_pairs = []
    for i, a in enumerate(end_units):
        for b in end_units[i + 1 :]:
            if a["line"] == b["line"] or a["kind"] != b["kind"] or (end_window is not None and abs(a["line"] - b["line"]) > end_window):
                continue
            pair = _rhyme_pair(a, b, "end")
            if pair and pair["rhyme_strength"] >= min_strength and not pair["trivial_inflectional_echo"]:
                rhyme_pairs.append(pair)

    # A one-word and two-word ending on the same pair of lines are one rhyme
    # event, not two. Keep the stronger evidence, preferring the longer span
    # when scores tie.
    by_line_pair = {}
    for pair in rhyme_pairs:
        key = tuple(sorted((pair["a"]["line"], pair["b"]["line"])))
        current = by_line_pair.get(key)
        span_length = len(pair["a"]["span"].split()) + len(pair["b"]["span"].split())
        current_length = len(current["a"]["span"].split()) + len(current["b"]["span"].split()) if current else -1
        if current is None or (pair["rhyme_strength"], span_length) > (current["rhyme_strength"], current_length):
            by_line_pair[key] = pair
    rhyme_pairs = list(by_line_pair.values())

    internal_pairs = []
    for line in lines:
        seen_pairs = set()
        for i, left in enumerate(line["words"]):
            for j, right in enumerate(line["words"][i + 1 :], i + 1):
                if left == right or left in FUNCTION_WORDS or right in FUNCTION_WORDS or (left, right) in seen_pairs:
                    continue
                seen_pairs.add((left, right))
                pair = _rhyme_pair(
                    {"line": line["index"], "span": left, "phrase": left, "kind": "internal_word"},
                    {"line": line["index"], "span": right, "phrase": right, "kind": "internal_word"},
                    "internal",
                )
                if pair and pair["rhyme_strength"] >= min_strength and not pair["trivial_inflectional_echo"]:
                    internal_pairs.append(pair)

    chains: dict[str, list[dict]] = {}
    for line in lines:
        key = " ".join(line["end_tail_key"])
        if key:
            chains.setdefault(key, []).append({"line": line["index"], "end_word": line["end_word"], "tail": line["end_tail"]})
    exact_chains = [members for members in chains.values() if len({item["end_word"] for item in members}) > 1 and len(members) > 1]

    return {
        "lines": [
            {
                "index": line["index"],
                "text": line["text"],
                "syllables": line["syllables"],
                "tokens": line["tokens"],
                "end_word": line["end_word"],
                "end_tail": line["end_tail"],
            }
            for line in lines
        ],
        "rhymes": sorted(rhyme_pairs, key=lambda item: item["rhyme_strength"], reverse=True),
        "internal_rhymes": sorted(internal_pairs, key=lambda item: item["rhyme_strength"], reverse=True),
        "exact_tail_chains": exact_chains,
        "summary": {
            "line_count": len(lines),
            "unknown_words": sorted({token["normalized"] for line in lines for token in line["tokens"] if not token["known"]}),
            "end_rhyme_count": len(rhyme_pairs),
            "internal_rhyme_count": len(internal_pairs),
        },
    }


def _dimension(raw, unit: str, status: str = "experimental", **extra):
    row = {"raw": raw, "unit": unit, "percentile": None, "status": status}
    row.update(extra)
    return row


def analyze_song(lyrics: str, resolver: PronunciationResolver | None = None, min_strength: float = 0.56) -> dict:
    """Analyze a song or verse into evidence, raw craft dimensions and video-ready findings.

    Dimensions are corpus-unscaled technical measurements, not quality ratings.
    Percentiles remain null until a reference corpus has been analyzed.
    """
    base = analyze_rhymes(lyrics, resolver=resolver, min_strength=min_strength)
    lines = base["lines"]
    line_count = len(lines)
    all_end_rhymes = base["rhymes"]
    end_rhymes = [pair for pair in all_end_rhymes if pair["classification"] in {"perfect", "multisyllabic_perfect", "slant"}]
    sound_texture = [pair for pair in all_end_rhymes if pair["classification"] in {"assonance", "consonance"}]
    all_internal = base["internal_rhymes"]
    internal = [pair for pair in all_internal if pair["classification"] in {"perfect", "multisyllabic_perfect", "slant"}]
    internal_texture = [pair for pair in all_internal if pair["classification"] in {"assonance", "consonance"}]

    total_tokens = sum(len(line["tokens"]) for line in lines)
    known_tokens = sum(1 for line in lines for token in line["tokens"] if token["known"])
    lexical_tokens = 0
    predicted_tokens = 0
    repaired_tokens = 0
    for line in lines:
        for token in line["tokens"]:
            hypotheses = token.get("hypotheses") or []
            if not hypotheses:
                continue
            provenance = hypotheses[0].get("provenance", "")
            transformations = hypotheses[0].get("transformations", [])
            if provenance in {"cmudict", "user_override"} and not transformations:
                lexical_tokens += 1
            elif provenance == "g2p-en":
                predicted_tokens += 1
            else:
                repaired_tokens += 1
    coverage = known_tokens / total_tokens if total_tokens else 0.0
    lexical_coverage = lexical_tokens / total_tokens if total_tokens else 0.0

    end_lines = {pair["a"]["line"] for pair in end_rhymes} | {pair["b"]["line"] for pair in end_rhymes}
    multisyllabic = [pair for pair in end_rhymes if min(pair.get("nuclei_a", 0), pair.get("nuclei_b", 0)) >= 2]
    slants = [pair for pair in end_rhymes if pair["classification"] == "slant"]
    echoes = [pair for pair in end_rhymes if pair.get("morphological_echo")]
    syllable_counts = [line["syllables"] for line in lines if line["syllables"]]
    mean_syllables = statistics.mean(syllable_counts) if syllable_counts else 0.0
    syllable_stdev = statistics.pstdev(syllable_counts) if len(syllable_counts) > 1 else 0.0
    syllable_cv = syllable_stdev / mean_syllables if mean_syllables else 0.0

    dimensions = {
        "end_rhyme_density": _dimension(len(end_rhymes) / line_count if line_count else 0.0, "strong_end_rhyme_events_per_line", supporting_events=len(end_rhymes)),
        "end_rhyme_participation": _dimension(len(end_lines) / line_count if line_count else 0.0, "fraction_of_lines_participating_in_end_rhyme", participating_lines=len(end_lines)),
        "multisyllabic_rhyme": _dimension(len(multisyllabic) / len(end_rhymes) if end_rhymes else 0.0, "fraction_of_end_rhyme_events_spanning_multiple_syllables", supporting_events=len(multisyllabic)),
        "internal_rhyme_density": _dimension(len(internal) / line_count if line_count else 0.0, "internal_rhyme_events_per_line", supporting_events=len(internal)),
        "sound_texture_density": _dimension(len(sound_texture) / line_count if line_count else 0.0, "end_assonance_or_consonance_events_per_line", supporting_events=len(sound_texture)),
        "internal_sound_texture_density": _dimension(len(internal_texture) / line_count if line_count else 0.0, "internal_assonance_or_consonance_events_per_line", supporting_events=len(internal_texture)),
        "slant_control": _dimension(statistics.mean(pair["rhyme_strength"] for pair in slants) if slants else None, "mean_uncalibrated_slant_strength", "uncalibrated", supporting_events=len(slants)),
        "echo_cheapness": _dimension(len(echoes) / len(end_rhymes) if end_rhymes else 0.0, "fraction_of_end_rhymes_with_long_shared_orthographic_suffix", supporting_events=len(echoes)),
        "structural_consistency": _dimension(max(0.0, 1.0 - syllable_cv), "inverse_syllable_count_coefficient_of_variation", "lyric_only_metrical_consistency", mean_syllables=mean_syllables, syllable_stdev=syllable_stdev),
        "soundplay_density": _dimension(None, "validated_soundplay_events_per_line", "not_ready"),
        "semantic_bridge_density": _dimension(None, "validated_semantic_bridge_events_per_line", "not_ready"),
    }

    findings = []

    def add_finding(kind, headline, line_numbers, spans, evidence, interest):
        findings.append({
            "type": kind,
            "lines": sorted(set(line_numbers)),
            "spans": spans,
            "headline": headline,
            "evidence": evidence,
            "display": {"highlight_phonemes": True, "confidence": min(0.95, max(0.2, interest)), "interest": round(interest, 4)},
        })

    for chain in sorted(base["exact_tail_chains"], key=len, reverse=True)[:4]:
        distinct = sorted({item["end_word"] for item in chain})
        tail_length = max((len(item["tail"]) for item in chain), default=0)
        interest = 0.42 + 0.08 * len(chain) + (0.16 if tail_length >= 4 else 0.0)
        add_finding(
            "exact_rhyme_chain",
            f"Exact rhyme chain across {len(chain)} line endings: {' / '.join(distinct[:4])}",
            [item["line"] for item in chain],
            [{"line": item["line"], "text": item["end_word"]} for item in chain],
            {"tail": chain[0]["tail"], "chain_length": len(chain), "classification": "exact_tail_chain"},
            interest,
        )

    for pair in multisyllabic[:5]:
        interest = 0.5 + pair["rhyme_strength"] * 0.35 - (0.12 if pair.get("morphological_echo") else 0.0)
        add_finding(
            "multisyllabic_rhyme",
            f"Multisyllabic rhyme: {pair['a']['span']} / {pair['b']['span']}",
            [pair["a"]["line"], pair["b"]["line"]],
            [{"line": pair["a"]["line"], "text": pair["a"]["span"]}, {"line": pair["b"]["line"], "text": pair["b"]["span"]}],
            {"classification": pair["classification"], "rhyme_strength": pair["rhyme_strength"], "morphological_echo": pair.get("morphological_echo", False), "shared_orthographic_suffix": pair.get("shared_orthographic_suffix", "")},
            interest,
        )

    internal_by_line = {}
    for pair in internal:
        internal_by_line.setdefault(pair["a"]["line"], []).append(pair)
    for line_index, pairs in sorted(internal_by_line.items(), key=lambda item: len(item[1]), reverse=True)[:4]:
        best = max(pairs, key=lambda pair: pair["rhyme_strength"])
        interest = 0.34 + min(0.22, 0.045 * len(pairs)) + best["rhyme_strength"] * 0.2
        add_finding(
            "internal_rhyme_cluster",
            f"Internal rhyme cluster on line {line_index + 1}: {best['a']['span']} / {best['b']['span']}",
            [line_index],
            [{"line": line_index, "text": best["a"]["span"]}, {"line": line_index, "text": best["b"]["span"]}],
            {"classification": best["classification"], "rhyme_strength": best["rhyme_strength"], "cluster_size": len(pairs)},
            interest,
        )

    if end_rhymes and len(echoes) / len(end_rhymes) >= 0.3:
        pair = max(echoes, key=lambda item: len(item.get("shared_orthographic_suffix", "")), default=None)
        if pair:
            add_finding(
                "morphological_echo_warning",
                f"Some rhymes are cheapened by shared endings such as {pair['a']['span']} / {pair['b']['span']}",
                [pair["a"]["line"], pair["b"]["line"]],
                [{"line": pair["a"]["line"], "text": pair["a"]["span"]}, {"line": pair["b"]["line"], "text": pair["b"]["span"]}],
                {"echo_fraction": len(echoes) / len(end_rhymes), "shared_orthographic_suffix": pair.get("shared_orthographic_suffix", "")},
                0.38,
            )

    if len(syllable_counts) >= 4 and dimensions["structural_consistency"]["raw"] >= 0.78:
        add_finding(
            "metrical_consistency",
            f"Line lengths are unusually consistent: mean {mean_syllables:.1f} syllables, spread {syllable_stdev:.1f}",
            [line["index"] for line in lines],
            [],
            {"syllable_counts": syllable_counts, "mean_syllables": mean_syllables, "syllable_stdev": syllable_stdev, "scope": "lyrics_only_not_audio_flow"},
            0.32,
        )

    findings.sort(key=lambda item: item["display"]["interest"], reverse=True)
    deduped_findings = []
    seen_findings = set()
    for item in findings:
        spans = tuple(sorted(span["text"].lower() for span in item["spans"]))
        key = (item["type"], spans)
        if key in seen_findings:
            continue
        seen_findings.add(key)
        deduped_findings.append(item)
    findings = deduped_findings
    for index, item in enumerate(findings, 1):
        item["display"]["interest_rank"] = index

    confidence = "high" if lexical_coverage >= 0.92 else "medium" if lexical_coverage >= 0.75 else "low"
    return {
        "schema": "song-analysis-v1",
        "coverage": {"known_word_rate": coverage, "lexical_coverage": lexical_coverage, "known_tokens": known_tokens, "lexical_tokens": lexical_tokens, "repaired_tokens": repaired_tokens, "g2p_predicted_tokens": predicted_tokens, "total_tokens": total_tokens, "analysis_confidence": confidence, "unknown_words": base["summary"]["unknown_words"]},
        "dimensions": dimensions,
        "top_findings": findings[:12],
        "evidence": base,
        "interpretation": "technical_craft_measurements_not_artistic_quality_ratings",
    }
