"""Exact and connected-speech alternative segmentation of phoneme streams."""

from __future__ import annotations

from dataclasses import dataclass, field

from .fluency import NGramFluency
from .lexicon import LexiconEntry, PronunciationLexicon
from .phoneme import is_vowel, stress_of, strip_stress
from .pronunciation import PronunciationResolver, normalize_word


@dataclass
class TrieNode:
    children: dict[str, "TrieNode"] = field(default_factory=dict)
    entries: list[LexiconEntry] = field(default_factory=list)


class PronunciationTrie:
    def __init__(self, lexicon: PronunciationLexicon, max_variants_per_word: int = 2):
        self.root = TrieNode()
        for word in sorted(lexicon.entries):
            entries = lexicon.entries[word][:max_variants_per_word]
            for entry in entries:
                self.insert(entry)

    def insert(self, entry: LexiconEntry) -> None:
        node = self.root
        for phoneme in entry.stress_stripped:
            node = node.children.setdefault(phoneme, TrieNode())
        node.entries.append(entry)

    def completions(self, target: tuple[str, ...], start: int):
        """Yield (end_position, entry) for lexicon pronunciations at start."""
        node = self.root
        for pos in range(start, len(target)):
            phoneme = target[pos]
            if phoneme not in node.children:
                break
            node = node.children[phoneme]
            for entry in node.entries:
                yield pos + 1, entry


def _collapse_geminates(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    for i in range(len(seq) - 1):
        if seq[i] == seq[i + 1] and not is_vowel(seq[i]):
            out.append((seq[:i] + seq[i + 1 :], f"degemination@{i}"))
    return out


def _flap_substitutions(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    for i, phone in enumerate(seq):
        if phone in {"T", "D"} and i > 0 and i < len(seq) - 1 and is_vowel(seq[i - 1]) and is_vowel(seq[i + 1]):
            replacement = "D" if phone == "T" else "T"
            out.append((seq[:i] + (replacement,) + seq[i + 1 :], f"flapping-voicing@{i}"))
    return out


def _vowel_reductions(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    reducible = {"AE", "EH", "IH", "UH", "AO", "AA", "ER"}
    for i, phone in enumerate(seq):
        if phone in reducible:
            out.append((seq[:i] + ("AH",) + seq[i + 1 :], f"vowel-reduction@{i}"))
    return out


def _vowel_unreductions(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    # Inverse-equivalence counterpart for citation vowels that are reduced in
    # connected speech. Keep this small and high-cost to avoid an explosion of
    # unconstrained vowel substitutions.
    out = []
    for i, phone in enumerate(seq):
        if phone == "AH":
            for replacement in ("IH", "EH", "AE"):
                out.append((seq[:i] + (replacement,) + seq[i + 1 :], f"vowel-unreduction-{replacement.lower()}@{i}"))
    return out


def _h_dropping(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    return [(seq[:i] + seq[i + 1 :], f"h-dropping@{i}") for i, p in enumerate(seq) if p == "HH"]


def _stop_deletion(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    stops = {"P", "B", "T", "D", "K", "G"}
    for i, phone in enumerate(seq):
        if phone in stops and (i == len(seq) - 1 or (i + 1 < len(seq) and not is_vowel(seq[i + 1]))):
            out.append((seq[:i] + seq[i + 1 :], f"stop-deletion@{i}"))
    return out




def _h_insertion(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    # Inverse-equivalence counterpart of h-dropping. This is not presented as
    # a natural production process; it lets a citation-form candidate carrying
    # HH match a stream in which that HH would have been deleted.
    out = []
    for i, phone in enumerate(seq):
        if is_vowel(phone) and (i == 0 or seq[i - 1] != "HH"):
            out.append((seq[:i] + ("HH",) + seq[i:], f"h-insertion-equivalence@{i}"))
    return out


def _geminate_insertion(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    for i, phone in enumerate(seq):
        if not is_vowel(phone):
            out.append((seq[: i + 1] + (phone,) + seq[i + 1 :], f"gemination-equivalence@{i}"))
    return out


def _yod_coalescence(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    for i in range(len(seq) - 1):
        pair = seq[i : i + 2]
        if pair == ("T", "Y"):
            out.append((seq[:i] + ("CH",) + seq[i + 2 :], f"yod-coalescence@{i}"))
        elif pair == ("D", "Y"):
            out.append((seq[:i] + ("JH",) + seq[i + 2 :], f"yod-coalescence@{i}"))
        elif pair == ("CH",):
            pass
    for i, phone in enumerate(seq):
        if phone == "CH":
            out.append((seq[:i] + ("T", "Y") + seq[i + 1 :], f"affricate-yod-expansion@{i}"))
        elif phone == "JH":
            out.append((seq[:i] + ("D", "Y") + seq[i + 1 :], f"affricate-yod-expansion@{i}"))
    return out


def _affricate_reinterpretation(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    out = []
    for i, phone in enumerate(seq):
        if phone == "CH":
            out.append((seq[:i] + ("T", "SH") + seq[i + 1 :], f"affricate-seam-expansion@{i}"))
        elif phone == "JH":
            out.append((seq[:i] + ("D", "ZH") + seq[i + 1 :], f"affricate-seam-expansion@{i}"))
    for i in range(len(seq) - 1):
        pair = seq[i : i + 2]
        if pair == ("T", "SH"):
            out.append((seq[:i] + ("CH",) + seq[i + 2 :], f"affricate-seam-collapse@{i}"))
        elif pair == ("D", "ZH"):
            out.append((seq[:i] + ("JH",) + seq[i + 2 :], f"affricate-seam-collapse@{i}"))
    return out


def _voicing(seq: tuple[str, ...]) -> list[tuple[tuple[str, ...], str]]:
    pairs = {"P": "B", "B": "P", "T": "D", "D": "T", "K": "G", "G": "K", "F": "V", "V": "F", "S": "Z", "Z": "S", "TH": "DH", "DH": "TH"}
    out = []
    for i, phone in enumerate(seq):
        if phone in pairs and (i == len(seq) - 1 or (0 < i < len(seq) - 1 and is_vowel(seq[i + 1]))):
            out.append((seq[:i] + (pairs[phone],) + seq[i + 1 :], f"voicing@{i}"))
    return out


TRANSFORM_RULES = {
    "degemination": (0.32, _collapse_geminates),
    "flapping": (0.20, _flap_substitutions),
    "vowel-reduction": (0.38, _vowel_reductions),
    "vowel-unreduction-equivalence": (0.46, _vowel_unreductions),
    "h-dropping": (0.35, _h_dropping),
    "h-insertion-equivalence": (0.48, _h_insertion),
    "gemination-equivalence": (0.42, _geminate_insertion),
    "stop-deletion": (0.48, _stop_deletion),
    "yod-coalescence": (0.28, _yod_coalescence),
    "affricate-seam": (0.30, _affricate_reinterpretation),
    "voicing": (0.30, _voicing),
}


def transformed_streams(
    phonemes: tuple[str, ...],
    enabled: list[str] | tuple[str, ...] | None = None,
    max_transformations: int = 2,
    max_variants: int = 160,
) -> list[tuple[tuple[str, ...], tuple[str, ...], float]]:
    """Generate bounded transformed streams as (sequence, operations, cost)."""
    enabled = tuple(TRANSFORM_RULES if enabled is None else enabled)
    stripped = strip_stress(phonemes)
    variants: list[tuple[tuple[str, ...], tuple[str, ...], float]] = [(stripped, (), 0.0)]
    seen = {stripped}
    frontier = [(stripped, (), 0.0)]
    for _depth in range(max_transformations):
        next_frontier = []
        for seq, ops, cost in frontier:
            for rule in enabled:
                if rule not in TRANSFORM_RULES:
                    continue
                rule_cost, fn = TRANSFORM_RULES[rule]
                for new_seq, op in fn(seq):
                    if len(new_seq) < 2 or len(variants) + len(next_frontier) >= max_variants:
                        continue
                    if new_seq in seen:
                        continue
                    # The same phonological process may apply multiple times in
                    # long speech, but one application is enough for the compact
                    # milestone fixtures and keeps the search bounded.
                    if any(existing.startswith(rule) for existing in ops):
                        continue
                    seen.add(new_seq)
                    item = (new_seq, ops + (op,), cost + rule_cost)
                    variants.append(item)
                    next_frontier.append(item)
        frontier = next_frontier
        if not frontier:
            break
    return variants[:max_variants]


def stress_cost(entry: LexiconEntry, target_segment: tuple[str, ...]) -> float:
    """Small stress-mismatch cost when segment lengths still align."""
    if len(entry.phonemes) != len(target_segment):
        return 0.12
    entry_stress = [stress_of(p) or 0 for p in entry.phonemes if is_vowel(p)]
    target_stress = [stress_of(p) or 0 for p in target_segment if is_vowel(p)]
    if not entry_stress or not target_stress or len(entry_stress) != len(target_stress):
        return 0.0
    mismatches = sum(0 if a == b or {a, b} <= {1, 2} else 1 for a, b in zip(entry_stress, target_stress))
    return mismatches / len(entry_stress) * 0.25


def _segmentation_signature(entries: list[LexiconEntry] | tuple[LexiconEntry, ...]) -> tuple[int, ...]:
    """Cumulative phoneme-boundary positions for one matched reading."""
    positions = []
    total = 0
    for entry in entries:
        total += len(entry.stress_stripped)
        positions.append(total)
    return tuple(positions)


def _homophone_class(entries: list[LexiconEntry] | tuple[LexiconEntry, ...]) -> tuple[tuple[str, ...], ...]:
    return tuple(entry.stress_stripped for entry in entries)


def _input_signatures(streams: list[tuple]) -> tuple[set[tuple[int, ...]], set[tuple[tuple[str, ...], ...]]]:
    signatures: set[tuple[int, ...]] = set()
    homophone_classes: set[tuple[tuple[str, ...], ...]] = set()
    for stream in streams:
        total = 0
        positions = []
        classes = []
        for hyp in stream:
            total += len(hyp.stress_stripped)
            positions.append(total)
            classes.append(hyp.stress_stripped)
        signatures.add(tuple(positions))
        homophone_classes.add(tuple(classes))
    return signatures, homophone_classes


def _input_signatures_by_stream(streams: list[tuple]) -> list[tuple[set[tuple[int, ...]], set[tuple[tuple[str, ...], ...]]]]:
    by_stream = []
    for stream in streams:
        total = 0
        positions = []
        classes = []
        for hyp in stream:
            total += len(hyp.stress_stripped)
            positions.append(total)
            classes.append(hyp.stress_stripped)
        by_stream.append(({tuple(positions)}, {tuple(classes)}))
    return by_stream


def _operation_position(op: str) -> int | None:
    try:
        return int(op.rsplit("@", 1)[1])
    except (IndexError, ValueError):
        return None


def _transformation_moves_seam(ops: tuple[str, ...] | list[str], input_signature: tuple[int, ...]) -> bool:
    """Whether a merger explicitly combines material across an input word seam.

    Positions in operation labels refer to the current transformed stream. This
    is exact for the first operation and a conservative approximation after a
    preceding insertion or deletion; the compact milestone rules rarely need
    deeper provenance than that.
    """
    boundaries = set(input_signature[:-1])
    for op in ops:
        pos = _operation_position(op)
        if pos is None:
            continue
        if (
            op.startswith("affricate-seam-collapse")
            or op.startswith("yod-coalescence")
            or op.startswith("degemination")
        ) and pos + 1 in boundaries:
            return True
    return False


def _classify_boundary(
    member: dict,
    input_signatures: set[tuple[int, ...]],
    input_homophone_classes: set[tuple[tuple[str, ...], ...]],
) -> str:
    seam_key = tuple(member["segmentation_signature"])
    phone_key = tuple(tuple(parts) for parts in member["homophone_class"])
    if any(_transformation_moves_seam(member.get("transformations", ()), signature) for signature in input_signatures):
        return "resegmented"
    if seam_key in input_signatures:
        return "homophone_respelling" if phone_key in input_homophone_classes else "seam_preserving_substitution"
    return "resegmented"


class OronymSearcher:
    def __init__(
        self,
        lexicon: PronunciationLexicon | None = None,
        fluency: NGramFluency | None = None,
        max_variants_per_word: int = 2,
    ):
        self.lexicon = lexicon or PronunciationLexicon.default()
        self.trie = PronunciationTrie(self.lexicon, max_variants_per_word=max_variants_per_word)
        self.fluency = fluency or NGramFluency()

    def segment_stream(
        self,
        target: tuple[str, ...],
        max_results: int = 20,
        max_expansions: int = 30000,
        beam_width: int = 500,
    ) -> list[dict]:
        """Beam exact segmentation of one stress-stripped stream.

        States are grouped by end position before pruning, so cumulative costs
        are compared only with alternatives covering the same amount of input.
        This avoids the starvation problem of a global priority queue, where
        thousands of cheap one-phoneme partial parses crowd out complete common
        readings.
        """
        n = len(target)
        states: list[list[tuple[float, tuple[str, ...], tuple[LexiconEntry, ...]]]] = [[] for _ in range(n + 1)]
        states[0].append((0.0, (), ()))
        expansions = 0
        for pos in range(n + 1):
            if not states[pos]:
                continue
            # Preserve variant evidence but avoid wasting beam slots on exact
            # duplicate orthographic readings at the same position.
            best_by_words: dict[tuple[str, ...], tuple[float, tuple[str, ...], tuple[LexiconEntry, ...]]] = {}
            for cost, words, entries in states[pos]:
                current = best_by_words.get(words)
                if current is None or cost < current[0]:
                    best_by_words[words] = (cost, words, entries)
            ranked_states = sorted(best_by_words.values(), key=lambda item: item[0])[:beam_width]
            states[pos] = ranked_states
            if pos == n:
                break
            for acc_cost, words, entries in ranked_states:
                if expansions >= max_expansions:
                    break
                expansions += 1
                for end, entry in self.trie.completions(target, pos):
                    segment = target[pos:end]
                    lexical_cost = self.fluency.frequencies.cost(entry.word)
                    orthographic_penalty = 0.55 if not entry.word.isalpha() else 0.0
                    edge = 0.62 * lexical_cost + 0.22 + orthographic_penalty + stress_cost(entry, segment)
                    states[end].append((acc_cost + edge, words + (entry.word,), entries + (entry,)))
            if expansions >= max_expansions:
                break

        completed = []
        for acc_cost, words, entries in states[n]:
            if words:
                completed.append({"words": list(words), "entries": list(entries), "search_cost": acc_cost})
        rescored = []
        for item in completed:
            words = tuple(item["words"])
            fluency_cost = self.fluency.phrase_cost(list(words))
            total_cost = 0.55 * fluency_cost + 0.45 * item["search_cost"] / max(len(words), 1)
            rescored.append({**item, "fluency_cost": fluency_cost, "cost": total_cost})
        rescored.sort(key=lambda item: item["cost"])
        return rescored[:max_results]

    def search(
        self,
        target: str,
        mode: str = "both",
        max_results: int = 20,
        max_input_streams: int = 2,
        transformations: list[str] | tuple[str, ...] | None = None,
        max_transformations: int = 2,
        include_input: bool = False,
        prioritize_resegmentation: bool = True,
    ) -> dict:
        resolver = PronunciationResolver(self.lexicon)
        streams = resolver.phrase_streams(target, max_streams=max_input_streams)
        input_words = tuple(token.normalized for token in resolver.pronounce(target).tokens)
        # Seam movement is judged against the pronunciation stream that
        # generated each hypothesis. Surface readings can therefore carry more
        # than one boundary classification; the merge below prefers a genuine
        # seam-moving derivation while recording ambiguity.
        stream_boundary_info = _input_signatures_by_stream(streams)
        # Retained for compatibility with the initial grouping pass.
        input_seams, input_homophone_classes = stream_boundary_info[0]
        readings: list[dict] = []
        stream_reports: list[dict] = []
        seen_variant_sequences: set[tuple[str, ...]] = set()
        for stream_index, stream in enumerate(streams):
            phonemes: list[str] = []
            for hyp in stream:
                phonemes.extend(hyp.phonemes)
            phones = tuple(phonemes)
            if mode == "exact":
                variants = [(strip_stress(phones), (), 0.0)]
            else:
                variants = transformed_streams(
                    phones,
                    enabled=transformations,
                    max_transformations=max_transformations,
                )
            stream_reports.append(
                {
                    "stream_index": stream_index,
                    "phonemes": list(phones),
                    "variant_count": len(variants),
                }
            )
            for variant_seq, ops, transform_cost in variants:
                variant_key = (variant_seq, ops)
                if variant_key in seen_variant_sequences:
                    continue
                seen_variant_sequences.add(variant_key)
                exact_only = not ops
                # Exact mode has already restricted variants; connected mode is
                # allowed to return exact readings as zero-cost members.
                internal_results = max(50, max_results)
                segments = self.segment_stream(variant_seq, max_results=internal_results)
                for seg in segments:
                    words = tuple(seg["words"])
                    if not include_input and words == input_words:
                        continue
                    fluency_cost = seg["fluency_cost"]
                    total_cost = 0.58 * fluency_cost + transform_cost + 0.12 * len(words) + 0.20 * seg["cost"]
                    readings.append(
                        {
                            "reading": " ".join(words),
                            "words": list(words),
                            "phonemes": [p for entry in seg["entries"] for p in entry.phonemes],
                            "mode": "exact" if exact_only else "connected-speech",
                            "transformations": list(ops),
                            "transformation_cost": transform_cost,
                            "fluency_cost": round(fluency_cost, 6),
                            "cost": round(total_cost, 6),
                            "cost_per_phoneme": round(total_cost / max(1, sum(len(e.stress_stripped) for e in seg["entries"])), 6),
                            "score": round(1.0 / (1.0 + total_cost), 6),
                            "word_provenance": [entry.provenance for entry in seg["entries"]],
                            "segmentation_signature": list(_segmentation_signature(seg["entries"])),
                            "homophone_class": [list(parts) for parts in _homophone_class(seg["entries"])],
                            "input_stream": stream_index,
                        }
                    )
        # Group homophone/orthographic variants that preserve the same seams.
        # They are different spellings of one phonetic segmentation, not
        # independent alternative readings. Resegmented readings are ranked
        # before seam-preserving respellings when requested because only the
        # former are oronymic wordplay in the strict sense.
        # First collapse pronunciation-variant duplicates of the same surface
        # reading. Alternate dictionary pronunciations are hypotheses within a
        # reading, not independent readings.
        surface_readings: dict[tuple, dict] = {}
        for reading in readings:
            seam_key = tuple(reading["segmentation_signature"])
            surface_key = (seam_key, tuple(reading["words"]))
            if surface_key not in surface_readings or reading["cost"] < surface_readings[surface_key]["cost"]:
                surface_readings[surface_key] = reading

        grouped: dict[tuple, list[dict]] = {}
        for reading in surface_readings.values():
            seam_key = tuple(reading["segmentation_signature"])
            phone_key = tuple(tuple(parts) for parts in reading["homophone_class"])
            key = (seam_key, phone_key)
            grouped.setdefault(key, []).append(reading)

        groups: list[dict] = []
        for (seam_key, phone_key), members in grouped.items():
            members.sort(key=lambda item: item["cost"])
            representative = dict(members[0])
            seam_preserving = seam_key in input_seams
            exact_homophone_class = phone_key in input_homophone_classes
            if not seam_preserving:
                boundary_relation = "resegmented"
            elif exact_homophone_class:
                boundary_relation = "homophone_respelling"
            else:
                boundary_relation = "seam_preserving_substitution"
            representative.update(
                {
                    "orthographic_variants": [member["reading"] for member in members[:12]],
                    "member_count": len(members),
                    "boundary_relation": boundary_relation,
                    "members": members[:8],
                    "_group_members": members,
                }
            )
            groups.append(representative)

        # Alternate input pronunciations can produce the same surface reading
        # through different pronunciation hypotheses. Merge those hypotheses
        # without letting a secondary citation variant erase a seam-preserving
        # interpretation under the primary pronunciation. Classification is
        # based on the best-matching hypothesis relative to the primary input
        # stream, while aggregate membership retains the alternatives as
        # evidence.
        merged_groups: dict[tuple[str, ...], dict] = {}
        for item in groups:
            surface_key = tuple(item["words"])
            members = list(item.get("_group_members", item.get("members", [])))
            if surface_key not in merged_groups:
                merged = dict(item)
                merged.pop("_group_members", None)
                merged["_variant_members"] = members
                merged_groups[surface_key] = merged
            else:
                merged_groups[surface_key]["_variant_members"].extend(members)

        groups = []
        for item in merged_groups.values():
            variants: dict[tuple, dict] = {}
            for member in item.pop("_variant_members"):
                variant_key = (tuple(member["words"]), tuple(member["phonemes"]), tuple(member["segmentation_signature"]))
                if variant_key not in variants or member["cost"] < variants[variant_key]["cost"]:
                    variants[variant_key] = member
            hypotheses = sorted(variants.values(), key=lambda member: member["cost"])
            classified = []
            for member in hypotheses:
                stream_index = int(member.get("input_stream", 0))
                signatures, homophone_classes = stream_boundary_info[min(stream_index, len(stream_boundary_info) - 1)]
                classified.append((_classify_boundary(member, signatures, homophone_classes), member))
            resegmented_hypotheses = [member for relation, member in classified if relation == "resegmented"]
            if resegmented_hypotheses:
                boundary_relation = "resegmented"
                representative_source = resegmented_hypotheses[0]
            else:
                homophone_hypotheses = [member for relation, member in classified if relation == "homophone_respelling"]
                if homophone_hypotheses:
                    boundary_relation = "homophone_respelling"
                    representative_source = homophone_hypotheses[0]
                else:
                    boundary_relation = "seam_preserving_substitution"
                    representative_source = hypotheses[0]
            boundary_ambiguous = len({relation for relation, _member in classified}) > 1

            group = dict(representative_source)
            spellings: dict[str, dict] = {}
            for member in hypotheses:
                spellings.setdefault(member["reading"], member)
            group.update(
                {
                    "orthographic_variants": list(spellings)[:12],
                    "surface_readings": list(spellings)[:256],
                    "member_count": len(hypotheses),
                    "boundary_relation": boundary_relation,
                    "boundary_ambiguous": boundary_ambiguous,
                    "members": hypotheses[:8],
                }
            )
            groups.append(group)

        if prioritize_resegmentation:
            groups.sort(key=lambda item: (0 if item["boundary_relation"] == "resegmented" else 1, item["cost"]))
        else:
            groups.sort(key=lambda item: item["cost"])
        ranked = groups[:max_results]
        for rank, item in enumerate(ranked, 1):
            item["rank"] = rank
        return {
            "target": target,
            "input_reading": " ".join(input_words),
            "input_streams": stream_reports,
            "raw_candidate_count": len(readings),
            "group_count": len(groups),
            "resegmented_group_count": sum(1 for item in groups if item["boundary_relation"] == "resegmented"),
            "seam_preserving_group_count": sum(1 for item in groups if item["boundary_relation"] != "resegmented"),
            "result_count": len(ranked),
            "best_resegmented_cost": min((item["cost"] for item in groups if item["boundary_relation"] == "resegmented"), default=None),
            "best_seam_preserving_cost": min((item["cost"] for item in groups if item["boundary_relation"] != "resegmented"), default=None),
            "seam_margin": (min((item["cost"] for item in groups if item["boundary_relation"] != "resegmented"), default=999.0) - min((item["cost"] for item in groups if item["boundary_relation"] == "resegmented"), default=999.0)),
            "results": ranked,
        }


_DEFAULT_SEARCHER: OronymSearcher | None = None


def default_oronym_searcher() -> OronymSearcher:
    global _DEFAULT_SEARCHER
    if _DEFAULT_SEARCHER is None:
        _DEFAULT_SEARCHER = OronymSearcher()
    return _DEFAULT_SEARCHER


def find_soundalikes(target: str, constraints: dict | None = None) -> dict:
    constraints = constraints or {}
    return default_oronym_searcher().search(target, **constraints)
