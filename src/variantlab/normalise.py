"""Normalisers that map a spelling to one form from a lexicon of common spellings.

The phonetic key was fixed before looking at the evaluation data (same spirit as ROMAN-ROBUST's normaliser): collapse
doubled letters, unify a few Roman Urdu spelling alternations, and drop vowels after the first letter.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

try:
    from rapidfuzz import process as _RFP
    from rapidfuzz.distance import Levenshtein as _RF
except ImportError:          # optional: a pure-Python fallback is used (much slower on the full data)
    _RF = _RFP = None

VOWELS = set("aeiouy")
SUBS = [("ph", "f"), ("ck", "k"), ("q", "k"), ("w", "v"), ("ee", "i"), ("oo", "u"), ("ou", "u")]


def levenshtein(a: str, b: str) -> int:
    if _RF is not None:
        return _RF.distance(a, b)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def phonetic_key(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for a, b in SUBS:
        w = w.replace(a, b)
    w = re.sub(r"(.)\1+", r"\1", w)                  # doubled letters
    return w[0] + "".join(ch for ch in w[1:] if ch not in VOWELS)


class Normaliser:
    def __init__(self, lexicon: Sequence[str]):
        self.lex = sorted(set(lexicon))
        self.by_len: Dict[int, List[str]] = defaultdict(list)
        self.by_key: Dict[str, List[str]] = defaultdict(list)
        for w in self.lex:
            self.by_len[len(w)].append(w)
            self.by_key[phonetic_key(w)].append(w)
        self._grams = None

    # edit distance --------------------------------------------------------
    def edit(self, q: str, k: int = 5, window: int = 3) -> List[str]:
        cands = [w for n in range(max(1, len(q) - window), len(q) + window + 1) for w in self.by_len.get(n, [])]
        if not cands:
            cands = self.lex
        if _RFP is not None:      # fast C search, then the same tie-breaking as the pure-Python path
            cands = [c for c, _, _ in _RFP.extract(q, cands, scorer=_RF.distance, limit=max(4 * k, 20))]
        return sorted(cands, key=lambda c: (levenshtein(q, c), abs(len(c) - len(q)), c))[:k]

    # character n-gram cosine ---------------------------------------------------
    @staticmethod
    def _vec(w: str) -> Counter:
        s = f"^{w}$"
        return Counter(s[i:i + n] for n in (2, 3) for i in range(len(s) - n + 1))

    def ngram(self, q: str, k: int = 5) -> List[str]:
        if self._grams is None:
            self._grams = {w: self._vec(w) for w in self.lex}
            self._norm = {w: math.sqrt(sum(v * v for v in g.values())) for w, g in self._grams.items()}
            self._index = defaultdict(set)
            for w, g in self._grams.items():
                for t in g:
                    self._index[t].add(w)
        qv = self._vec(q)
        qn = math.sqrt(sum(v * v for v in qv.values()))
        cands = set().union(*(self._index.get(t, set()) for t in qv)) or set(self.lex)
        score = lambda c: sum(v * self._grams[c].get(t, 0) for t, v in qv.items()) / (qn * self._norm[c] or 1)
        return sorted(cands, key=lambda c: (-score(c), c))[:k]

    # phonetic key, ties broken by edit distance -----------------------------------
    def phonetic(self, q: str, k: int = 5) -> List[str]:
        same = self.by_key.get(phonetic_key(q), [])
        ranked = sorted(same, key=lambda c: (levenshtein(q, c), c))
        if len(ranked) < k:
            ranked += [c for c in self.edit(q, k + len(ranked)) if c not in ranked]
        return ranked[:k]

    def identity(self, q: str, k: int = 5) -> List[str]:
        return [q] if q in self.by_len.get(len(q), []) else []

    def predict(self, method: str, q: str, k: int = 5) -> List[str]:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        return getattr(self, method)(q, k)


METHODS = ("identity", "edit", "ngram", "phonetic")
