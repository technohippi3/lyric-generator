"""Optional G2P-backed pronunciation expansion for out-of-vocabulary words."""

from __future__ import annotations

import os
import re
from functools import lru_cache

# The reference g2p-en model performs many tiny NumPy operations. Threaded BLAS
# makes that workload orders of magnitude slower, so cap threads before NumPy
# is imported by the optional dependency.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

from .lexicon import LexiconEntry

_LETTER_NAMES = {
    "A": "EY1", "B": "B IY1", "C": "S IY1", "D": "D IY1", "E": "IY1",
    "F": "EH1 F", "G": "JH IY1", "H": "EY1 CH", "I": "AY1", "J": "JH EY1",
    "K": "K EY1", "L": "EH1 L", "M": "EH1 M", "N": "EH1 N", "O": "OW1",
    "P": "P IY1", "Q": "K Y UW1", "R": "AA1 R", "S": "EH1 S", "T": "T IY1",
    "U": "Y UW1", "V": "V IY1", "W": "D AH1 B AH0 L Y UW0", "X": "EH1 K S",
    "Y": "W AY1", "Z": "Z IY1",
}
_LEXICALIZED_ACRONYMS = {"HODL", "FOMO", "YOLO"}
_VALID_PHONE = re.compile(r"^[A-Z]{1,3}[0-2]?$")


@lru_cache(maxsize=1)
def _g2p_model():
    try:
        from g2p_en import G2p
    except Exception:
        return None
    try:
        return G2p()
    except Exception:
        return None


def g2p_available() -> bool:
    return _g2p_model() is not None


def pronounce_word(word: str) -> tuple[str, ...] | None:
    """Predict one CMU-style pronunciation for a single word.

    All-caps tokens are spelled letter by letter unless listed as lexicalized
    acronym-derived words such as HODL. The underlying optional model is used
    for ordinary alphabetic words. No pronunciation is invented for multiword
    strings here; callers concatenate word hypotheses explicitly.
    """
    original = word.strip()
    if not original:
        return None
    if any(char.isdigit() for char in original):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9'-]*", original):
            return None
        pieces = re.findall(r"[A-Za-z]+|[0-9]+", original)
        phones: list[str] = []
        try:
            import inflect
            number_words = inflect.engine()
        except Exception:
            number_words = None
        for piece in pieces:
            if piece.isdigit():
                if number_words is None:
                    return None
                text = number_words.number_to_words(int(piece)).replace("-", " ").replace(",", "")
                for number_piece in text.split():
                    part_phones = pronounce_word(number_piece)
                    if part_phones is None:
                        return None
                    phones.extend(part_phones)
            else:
                part_phones = pronounce_word(piece)
                if part_phones is None:
                    return None
                phones.extend(part_phones)
        return tuple(phones) if phones else None
    if not re.fullmatch(r"[A-Za-z][A-Za-z'-]*", original):
        return None
    if len(original) > 1 and original.isupper() and original not in _LEXICALIZED_ACRONYMS:
        if not all(char in _LETTER_NAMES for char in original):
            return None
        return tuple(phone for char in original for phone in _LETTER_NAMES[char].split())
    model = _g2p_model()
    if model is None:
        return None
    try:
        # Bypass sentence tokenization and POS tagging. The benchmark operates
        # on citation-form single words, for which the model's CMU lookup or
        # neural predictor is the relevant path; POS tagging dominates runtime.
        key = original.lower()
        if key in model.cmu:
            raw = model.cmu[key][0]
        elif key in model.homograph2features:
            raw = model.homograph2features[key][0]
        else:
            raw = model.predict(key)
    except Exception:
        return None
    phones = tuple(part.upper() for part in raw if isinstance(part, str) and _VALID_PHONE.fullmatch(part.strip().upper()))
    return phones or None


def g2p_entry(word: str) -> LexiconEntry | None:
    phones = pronounce_word(word)
    if phones is None:
        return None
    return LexiconEntry(word=word.lower(), phonemes=phones, variant=1, provenance="g2p-en", comment="predicted")
