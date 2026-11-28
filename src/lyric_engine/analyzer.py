"""Basic deterministic verse rhyme analysis."""

from __future__ import annotations

import re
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



def _best_phonemes(phrase: str, resolver: PronunciationResolver) -> tuple[str, ...]:
    streams = resolver.phrase_streams(phrase, max_streams=1)
    if not streams:
        return ()
    return tuple(phoneme for hyp in streams[0] for phoneme in hyp.phonemes)


def _trim_shared_prefix_tokens(a: str, b: str) -> tuple[str, str]:
    """Drop identical leading tokens and leading function words before width
    measurement. Repeated words are repetition, not rhyme correspondence, and
    reduced vowels in shared articles or pronouns match trivially.
    """
    ta, tb = a.lower().split(), b.lower().split()
    while ta and tb and (ta[0] == tb[0] or ta[0] in FUNCTION_WORDS or tb[0] in FUNCTION_WORDS):
        if ta[0] in FUNCTION_WORDS:
            ta = ta[1:]
        elif tb[0] in FUNCTION_WORDS:
            tb = tb[1:]
        else:
            ta, tb = ta[1:], tb[1:]
    return " ".join(ta) if ta else a, " ".join(tb) if tb else b


def _correspondence_width(a: str, b: str, resolver: PronunciationResolver | None, pa: tuple[str, ...] | None = None, pb: tuple[str, ...] | None = None) -> int:
    """Count corresponding vowel nuclei backward from the end of two spans.

    Unlike tail nuclei, this measures correspondence across the whole span, so
    a two-word multi like "makin changes / distant strangers" can score wider
    than a feminine ending such as "thievin / grieving". A vowel counts only
    when the vowels themselves match closely and at least one neighbouring
    aligned consonant within the surrounding syllable region also matches, so
    open-vowel coincidences in function-word material do not inflate the
    count. Identical leading tokens are stripped first because repetition is
    not rhyme correspondence. Alignment substitutions below 0.4 count as
    correspondence; the count stops at the first vowel that does not
    correspond. This is a heuristic width measure, not a perceptual judgment.
    """
    from .alignment import align_sequences
    from .phoneme import is_vowel, phoneme_distance, stress_of

    resolver = resolver or PronunciationResolver(PronunciationLexicon.default())
    if pa is None or pb is None:
        ta, tb = _trim_shared_prefix_tokens(a, b)
        pa, pb = _best_phonemes(ta, resolver), _best_phonemes(tb, resolver)
    if not pa or not pb:
        return 0
    alignment = align_sequences(pa, pb)
    ops = list(alignment.operations)
    width = 0

    def has_consonant_support(index: int) -> bool:
        # Look at the nearest aligned consonant pairs within two positions in
        # either direction; one close consonant match is enough support.
        for delta in (-2, -1, 1, 2):
            neighbour = index + delta
            if 0 <= neighbour < len(ops):
                op = ops[neighbour]
                if op.a is not None and op.b is not None and not is_vowel(op.a) and not is_vowel(op.b):
                    if phoneme_distance(op.a, op.b) <= 0.4:
                        return True
        return False

    for index in range(len(ops) - 1, -1, -1):
        op = ops[index]
        if op.a is not None and op.b is not None:
            if is_vowel(op.a) and is_vowel(op.b):
                if phoneme_distance(op.a, op.b) <= 0.4:
                    stressed = (stress_of(op.a) or 0) >= 1 or (stress_of(op.b) or 0) >= 1
                    if stressed or has_consonant_support(index):
                        width += 1
                        continue
                    # Unstressed vowels without consonant support are neutral:
                    # they neither extend nor end the correspondence region.
                    continue
                break
            if not is_vowel(op.a) and not is_vowel(op.b):
                continue
            break
        # A gap involving a vowel is a syllable with no counterpart, so the
        # correspondence region ends here. Consonant-only gaps are neutral.
        gap_phoneme = op.a if op.a is not None else op.b
        if gap_phoneme is not None and is_vowel(gap_phoneme):
            break
    return width



# Endings that make multisyllabic rhymes cheap: correspondence in the final
# syllable comes free with the grammar rather than the writing. Orthographic
# comparison normalizes the g-dropped and spelling-variant forms of the same
# ending so mixed pairs like "thievin / grieving" are still caught.
# Families group spellings of the same phonetic ending: -tion/-sion are both
# /shun/, -ence/-ents share the reduced vowel plus final consonant(s), and so
# on. The longest match wins.
# Each family pairs its spellings with the minimum stem length needed before
# the ending is plausibly a suffix. -ing needs three stem letters because the
# letter sequence is so often part of the root (king, ring, sing); Latinate
# endings almost never are, so shorter stems suffice there.
_CHEAP_ENDING_FAMILIES = (
    (("ing",), 3),
    (("tion", "sion", "cion"), 1),
    (("ence", "ents", "ense"), 1),
    (("ance", "ants", "anse"), 1),
    (("ness",), 1),
    (("less",), 1),
    (("ment",), 1),
    # Short endings -ly/-ed/-es/-er are excluded: they are so often part of
    # the root (fly, bed, need, mother) that orthographic matching cannot
    # separate grammatical use from coincidence.
)


def _normalize_ending_form(word: str, lexicon_lookup=None) -> str:
    word = word.lower().strip("'")
    if word.endswith("in'") or (word.endswith("in") and not word.endswith("ing")):
        rewritten = word[: word.rfind("in")] + "ing"
        # pain rewritten to "paing" is nonsense: only accept the rewrite when
        # the implied verb stem exists. With no lexicon available, fall back
        # to accepting it and let stem-length checks limit the damage.
        if lexicon_lookup is not None:
            stem = rewritten[:-3]
            if not (lexicon_lookup(stem) or lexicon_lookup(stem + "e")):
                return word
        return rewritten
    return word


def _final_word(span: str) -> str:
    parts = span.lower().split()
    return parts[-1] if parts else span.lower()


def _ending_forms(word: str, lexicon_lookup=None) -> tuple[str, ...]:
    base = _normalize_ending_form(word, lexicon_lookup)
    forms = [base]
    # Plural and singular forms of the same ending family are equally cheap.
    if base.endswith("s") and len(base) > 1:
        forms.append(base[:-1])
    else:
        forms.append(base + "s")
    return tuple(forms)


def _grammatical_ending_echo(a: str, b: str, lexicon_lookup=None) -> bool:
    wa, wb = _final_word(a), _final_word(b)
    if wa == wb:
        return False
    for fa in _ending_forms(wa, lexicon_lookup):
        for fb in _ending_forms(wb, lexicon_lookup):
            for family, min_stem in _CHEAP_ENDING_FAMILIES:
                hit_a = next((ending for ending in family if fa.endswith(ending)), None)
                hit_b = next((ending for ending in family if fb.endswith(ending)), None)
                if hit_a and hit_b:
                    stem_a = fa[: -len(hit_a)]
                    stem_b = fb[: -len(hit_b)]
                    if len(stem_a) >= min_stem and len(stem_b) >= min_stem and stem_a != stem_b:
                        return True
    return False



def _suffix_has_real_stems(a: str, b: str, suffix: str) -> bool:
    stem_a = a.lower()[: len(a.lower()) - len(suffix)] if suffix else ""
    stem_b = b.lower()[: len(b.lower()) - len(suffix)] if suffix else ""
    return len(stem_a) >= 2 and len(stem_b) >= 2


def _strip_trailing_parentheticals(line: str) -> str:
    """Remove trailing parenthesized groups (backing vocals, adlibs) so line
    endings reflect the lead vocal. The text is kept intact everywhere for
    display; only ending extraction uses this. If stripping would remove the
    whole line, the line is left unchanged."""
    stripped = line
    while True:
        shorter = re.sub(r"\s*\([^()]*\)\s*$", "", stripped)
        if shorter == stripped or not shorter.strip():
            return stripped
        stripped = shorter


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
    # LRCLIB-style transcriptions put backing vocals and adlibs in trailing
    # parentheses. They are sung, but they are not the line's ending for rhyme
    # purposes: treating them as endings both hides the real end rhyme and
    # manufactures junk chains on melodic syllables like ooh and ah.
    ending_text = _strip_trailing_parentheticals(line)
    end_tokens = [token for token in tokens if token["start"] < len(ending_text)] or tokens
    end_words = [token["normalized"] for token in end_tokens]
    end_phonemes = [phoneme for token in end_tokens for phoneme in token["phonemes"]]
    tail = rhyme_tail(tuple(end_phonemes)) if end_phonemes and end_tokens and end_tokens[-1]["known"] else None
    words = [token["normalized"] for token in tokens]
    return {
        "index": index,
        "text": line,
        "tokens": tokens,
        "words": words,
        "end_words": end_words,
        "end_token_known": bool(end_tokens and end_tokens[-1]["known"]),
        "syllables": syllables,
        "phonemes": phonemes,
        "end_word": end_words[-1] if end_words else None,
        "end_tail": list(tail.phonemes) if tail else [],
        "end_tail_key": list(tail.key) if tail else [],
    }


def _shared_terminal_frame_length(text_a: str, text_b: str) -> int:
    """Length of the longest common word suffix of two lines.

    Two lines that end in the same multi-word phrase are repetition, not
    rhyme: any apparent rhyme between their endings is an artifact of the
    repeated frame rather than craft. Punctuation and case are normalized.
    """

    def words(text: str) -> list[str]:
        text = _strip_trailing_parentheticals(text.lower())
        return [token.strip(".,!?;:\"()'\"") for token in text.split() if token.strip(".,!?;:\"()'\"")]

    wa, wb = words(text_a), words(text_b)
    length = 0
    while length < min(len(wa), len(wb)) and wa[-1 - length] == wb[-1 - length]:
        length += 1
    return length


def _rhyme_pair(a: dict, b: dict, scope: str, resolver: PronunciationResolver | None = None) -> dict | None:
    # Shared leading tokens (identical words or function words) are trimmed
    # before scoring. They lie before the anchor so they never affect tail
    # extraction, but if left in place they would inflate correspondence
    # width with repetition or trivially matching reduced vowels. The
    # displayed span remains the original.
    phrase_a, phrase_b = _trim_shared_prefix_tokens(a["phrase"], b["phrase"])
    comparison = compare_rhyme(phrase_a, phrase_b, resolver=resolver, anchor="last_stressed")
    best = comparison.get("best")
    if not best or best["classification"] == "none":
        return None
    if best["classification"] in {"assonance", "consonance"} and best["rhyme_strength"] < 0.55:
        return None
    width = _correspondence_width(
        phrase_a,
        phrase_b,
        resolver,
        tuple(best.get("a_phonemes") or ()) or None,
        tuple(best.get("b_phonemes") or ()) or None,
    )
    suffix = shared_orthographic_suffix(a["span"], b["span"])
    trivial_echo = _trivial_inflectional_echo(a["span"], b["span"])
    lexicon_lookup = resolver.lexicon.lookup if resolver is not None else None
    grammatical_echo = _grammatical_ending_echo(a["span"], b["span"], lexicon_lookup)
    return {
        "a": a,
        "b": b,
        "scope": scope,
        "classification": best["classification"],
        "rhyme_strength": best["rhyme_strength"],
        "correspondence_width": width,
        "vowel_correspondence": best["vowel_correspondence"],
        "consonant_correspondence": best["consonant_correspondence"],
        "stress_compatibility": best["stress_compatibility"],
        "nuclei_a": best.get("nuclei_a", 0),
        "nuclei_b": best.get("nuclei_b", 0),
        "novel_rhyme": best.get("novel_rhyme", True),
        "shared_orthographic_suffix": suffix,
        "morphological_echo": len(suffix) >= 5 or (len(suffix) >= 4 and _suffix_has_real_stems(a["span"], b["span"], suffix)) or grammatical_echo,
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

    # Repeated hook lines are performance structure, not additional craft.
    # Exact duplicate lines are excluded from pair generation and chains after
    # their first occurrence; they remain visible in the line evidence, and
    # the exclusion count is reported in the summary.
    seen_line_text: set[str] = set()
    duplicate_lines = 0
    active_lines = []
    for line in lines:
        key = " ".join(line["words"])
        if key and key in seen_line_text:
            duplicate_lines += 1
            continue
        seen_line_text.add(key)
        active_lines.append(line)

    lines_by_index = {line["index"]: line for line in lines}
    end_units = []
    for line in active_lines:
        # A line whose final word is unresolved cannot end-rhyme: its tail is
        # unknown. Building units anyway would silently score the previous
        # word's tail in two-word endings.
        if line["end_word"] and line["end_token_known"]:
            end_units.append({"line": line["index"], "span": line["end_word"], "phrase": line["end_word"], "kind": "line_end"})
            if len(line["end_words"]) >= 2:
                phrase = " ".join(line["end_words"][-2:])
                end_units.append({"line": line["index"], "span": phrase, "phrase": phrase, "kind": "line_end_two_word"})

    rhyme_pairs = []
    for i, a in enumerate(end_units):
        for b in end_units[i + 1 :]:
            if a["line"] == b["line"] or a["kind"] != b["kind"] or (end_window is not None and abs(a["line"] - b["line"]) > end_window):
                continue
            if _shared_terminal_frame_length(lines_by_index[a["line"]]["text"], lines_by_index[b["line"]]["text"]) >= 2:
                continue
            pair = _rhyme_pair(a, b, "end", resolver)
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
    for line in active_lines:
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
                    resolver,
                )
                if pair and pair["rhyme_strength"] >= min_strength and not pair["trivial_inflectional_echo"]:
                    internal_pairs.append(pair)

    chains: dict[str, list[dict]] = {}
    for line in active_lines:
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
            "active_line_count": len(active_lines),
            "duplicate_lines_excluded": duplicate_lines,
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
    # Dimensions measure writing craft over deduplicated lines: repeated hook
    # lines are excluded from pair generation, so their repetitions should not
    # dilute the denominators either. The performed line count remains in the
    # evidence summary.
    line_count = base["summary"]["active_line_count"] or len(lines)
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

    # Rhyme pairs are combinatorial within a chain: n chained lines produce
    # n*(n-1)/2 pairs, so raw pair counts measure chain length more than rhyme
    # coverage. For the density dimension, greedily match each line to at most
    # one partner, strongest first, so a fully rhymed quatrain contributes two
    # links regardless of whether its scheme is AAAA or AABB. Raw pair counts
    # remain available as supporting evidence.
    matched_pairs = []
    used_lines: set[int] = set()
    for pair in sorted(end_rhymes, key=lambda item: item["rhyme_strength"], reverse=True):
        if pair["a"]["line"] in used_lines or pair["b"]["line"] in used_lines:
            continue
        used_lines.add(pair["a"]["line"])
        used_lines.add(pair["b"]["line"])
        matched_pairs.append(pair)

    # Rhyme group sizes: connected components of lines linked by strong end
    # rhyme. Group size carries information that non-overlapping density
    # cannot: a quatrain-long monorhyme reads differently from two couplets.
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    for pair in end_rhymes:
        union(pair["a"]["line"], pair["b"]["line"])
    groups: dict[int, set[int]] = {}
    for pair in end_rhymes:
        for line_index in (pair["a"]["line"], pair["b"]["line"]):
            groups.setdefault(find(line_index), set()).add(line_index)
    group_sizes = sorted((len(members) for members in groups.values()), reverse=True)

    internal_matched = []
    internal_used: set[tuple[int, str]] = set()
    for pair in sorted(internal, key=lambda item: item["rhyme_strength"], reverse=True):
        ka = (pair["a"]["line"], pair["a"]["span"])
        kb = (pair["b"]["line"], pair["b"]["span"])
        if ka in internal_used or kb in internal_used:
            continue
        internal_used.add(ka)
        internal_used.add(kb)
        internal_matched.append(pair)

    end_lines = {pair["a"]["line"] for pair in end_rhymes} | {pair["b"]["line"] for pair in end_rhymes}
    widths = [pair.get("correspondence_width", 0) for pair in end_rhymes]
    multisyllabic = [pair for pair in end_rhymes if pair.get("correspondence_width", 0) >= 2]
    extended_multis = [pair for pair in end_rhymes if pair.get("correspondence_width", 0) >= 3]
    slants = [pair for pair in end_rhymes if pair["classification"] == "slant"]
    echoes = [pair for pair in end_rhymes if pair.get("morphological_echo")]
    syllable_counts = [line["syllables"] for line in lines if line["syllables"]]
    mean_syllables = statistics.mean(syllable_counts) if syllable_counts else 0.0
    syllable_stdev = statistics.pstdev(syllable_counts) if len(syllable_counts) > 1 else 0.0
    syllable_cv = syllable_stdev / mean_syllables if mean_syllables else 0.0

    dimensions = {
        "end_rhyme_density": _dimension(len(matched_pairs) / line_count if line_count else 0.0, "greedy_nonoverlapping_end_rhyme_links_per_line", supporting_events=len(matched_pairs), raw_pair_events=len(end_rhymes)),
        "end_rhyme_participation": _dimension(len(end_lines) / line_count if line_count else 0.0, "fraction_of_lines_participating_in_end_rhyme", participating_lines=len(end_lines)),
        "end_rhyme_grouping": _dimension(statistics.mean(group_sizes) if group_sizes else 0.0, "mean_rhyme_group_size_in_lines", max_group_size=max(group_sizes, default=0), group_count=len(group_sizes)),
        "multisyllabic_rhyme": _dimension(statistics.mean(widths) if widths else 0.0, "mean_correspondence_width_in_nuclei_over_end_rhyme_events", supporting_events=len(multisyllabic), fraction_width_2plus=len(multisyllabic) / len(end_rhymes) if end_rhymes else 0.0, fraction_width_3plus=len(extended_multis) / len(end_rhymes) if end_rhymes else 0.0),
        "internal_rhyme_density": _dimension(len(internal_matched) / line_count if line_count else 0.0, "greedy_nonoverlapping_internal_rhyme_links_per_line", "not_ready", supporting_events=len(internal_matched), raw_pair_events=len(internal)),
        "sound_texture_density": _dimension(len(sound_texture) / line_count if line_count else 0.0, "end_assonance_or_consonance_events_per_line", supporting_events=len(sound_texture)),
        "internal_sound_texture_density": _dimension(len(internal_texture) / line_count if line_count else 0.0, "internal_assonance_or_consonance_events_per_line", supporting_events=len(internal_texture)),
        "slant_control": _dimension(statistics.mean(pair["rhyme_strength"] for pair in slants) if slants else None, "mean_uncalibrated_slant_strength", "uncalibrated", supporting_events=len(slants)),
        "echo_cheapness": _dimension(len(echoes) / len(end_rhymes) if end_rhymes else 0.0, "fraction_of_end_rhymes_with_shared_orthographic_or_grammatical_ending", supporting_events=len(echoes)),
        "structural_consistency": _dimension(max(0.0, 1.0 - syllable_cv), "inverse_syllable_count_coefficient_of_variation", "lyric_only_metrical_consistency", mean_syllables=mean_syllables, syllable_stdev=syllable_stdev),
        "soundplay_density": _dimension(None, "validated_soundplay_events_per_line", "not_ready"),
        "semantic_bridge_density": _dimension(None, "validated_semantic_bridge_events_per_line", "not_ready"),
    }

    findings = []

    def add_finding(kind, headline, line_numbers, spans, evidence, interest, confidence):
        findings.append({
            "type": kind,
            "lines": sorted(set(line_numbers)),
            "spans": spans,
            "headline": headline,
            "evidence": evidence,
            "display": {"highlight_phonemes": True, "confidence": round(min(0.95, max(0.2, confidence)), 4), "interest": round(interest, 4)},
        })

    chain_candidates = sorted(base["exact_tail_chains"], key=len, reverse=True)[:12]
    chain_rows = []
    for chain in chain_candidates:
        distinct = sorted({item["end_word"] for item in chain})
        tail_length = max((len(item["tail"]) for item in chain), default=0)
        # Interest rewards distinct rhyming words, not repetitions. A hook
        # that repeats one rhyme word ten times is structurally trivial, so
        # the distinct-word contribution is capped and repetition-heavy chains
        # are penalized.
        repetition_ratio = len(chain) / max(len(distinct), 1)
        interest = 0.3 + 0.07 * min(len(distinct), 6) + (0.14 if tail_length >= 4 else 0.0)
        if repetition_ratio > 2.0:
            interest -= min(0.25, 0.06 * (repetition_ratio - 2.0))
        # Confidence is evidentiary, not interestingness: exact tail identity
        # is deterministic and trustworthy regardless of how dull the chain is.
        confidence = 0.9
        chain_rows.append((interest, confidence, chain, distinct))
    chain_rows.sort(key=lambda row: row[0], reverse=True)
    for interest, confidence, chain, distinct in chain_rows[:4]:
        add_finding(
            "exact_rhyme_chain",
            f"Exact rhyme chain across {len(chain)} line endings: {' / '.join(distinct[:4])}",
            [item["line"] for item in chain],
            [{"line": item["line"], "text": item["end_word"]} for item in chain],
            {"tail": chain[0]["tail"], "chain_length": len(chain), "distinct_words": len(distinct), "classification": "exact_tail_chain"},
            interest,
            confidence,
        )

    interesting_multis = sorted(multisyllabic, key=lambda item: (item.get("correspondence_width", 0), item["rhyme_strength"]), reverse=True)
    for pair in interesting_multis[:5]:
        width = pair.get("correspondence_width", 2)
        interest = 0.42 + 0.08 * min(width, 5) + pair["rhyme_strength"] * 0.15 - (0.12 if pair.get("morphological_echo") else 0.0)
        confidence = 0.35 + pair["rhyme_strength"] * 0.55
        add_finding(
            "multisyllabic_rhyme",
            f"Multisyllabic rhyme: {pair['a']['span']} / {pair['b']['span']}",
            [pair["a"]["line"], pair["b"]["line"]],
            [{"line": pair["a"]["line"], "text": pair["a"]["span"]}, {"line": pair["b"]["line"], "text": pair["b"]["span"]}],
            {"classification": pair["classification"], "rhyme_strength": pair["rhyme_strength"], "correspondence_width": width, "morphological_echo": pair.get("morphological_echo", False), "shared_orthographic_suffix": pair.get("shared_orthographic_suffix", "")},
            interest,
            confidence,
        )

    # Internal-rhyme clusters are deliberately not emitted as findings:
    # fixture precision for internal detection is too low for video callouts.
    # The raw evidence stays in the analysis for inspection.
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
                0.8,
            )

    if len(syllable_counts) >= 4 and dimensions["structural_consistency"]["raw"] >= 0.78:
        add_finding(
            "metrical_consistency",
            f"Line lengths are unusually consistent: mean {mean_syllables:.1f} syllables, spread {syllable_stdev:.1f}",
            [line["index"] for line in lines],
            [],
            {"syllable_counts": syllable_counts, "mean_syllables": mean_syllables, "syllable_stdev": syllable_stdev, "scope": "lyrics_only_not_audio_flow"},
            0.32,
            0.85,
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

    # End-rhyme analysis depends on line-final words specifically. Overall
    # lexical coverage can look healthy while every line-final slang term is
    # unresolved, so confidence weighs both.
    end_tokens = [line["tokens"][-1] for line in lines if line["tokens"]]
    end_known = sum(1 for token in end_tokens if token["known"])
    end_coverage = end_known / len(end_tokens) if end_tokens else 0.0
    end_lexical = sum(
        1
        for token in end_tokens
        if token["known"] and token.get("hypotheses") and token["hypotheses"][0].get("provenance") in {"cmudict", "user_override"} and not token["hypotheses"][0].get("transformations")
    )
    end_lexical_coverage = end_lexical / len(end_tokens) if end_tokens else 0.0
    effective_coverage = min(lexical_coverage, end_lexical_coverage)
    confidence = "high" if effective_coverage >= 0.92 else "medium" if effective_coverage >= 0.75 else "low"
    g2p_active = predicted_tokens > 0
    return {
        "schema": "song-analysis-v1",
        "coverage": {"known_word_rate": coverage, "lexical_coverage": lexical_coverage, "end_word_coverage": end_coverage, "end_word_lexical_coverage": end_lexical_coverage, "g2p_active": g2p_active, "known_tokens": known_tokens, "lexical_tokens": lexical_tokens, "repaired_tokens": repaired_tokens, "g2p_predicted_tokens": predicted_tokens, "total_tokens": total_tokens, "analysis_confidence": confidence, "unknown_words": base["summary"]["unknown_words"]},
        "dimensions": dimensions,
        "top_findings": findings[:12],
        "evidence": base,
        "interpretation": "technical_craft_measurements_not_artistic_quality_ratings",
    }
