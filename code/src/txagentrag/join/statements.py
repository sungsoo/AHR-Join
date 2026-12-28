"""Hyper-relational statements as join records (INS-v2), so the same operator runs outside chemistry.

A representation is a tab-separated token string: ``s:<subject>``, ``o:<object>`` and ``<qualifier relation>=<value>``.
Missing fields are simply absent.  The relation travels as the blocking qualifier ("target").
"""
from __future__ import annotations

from itertools import count
from types import SimpleNamespace


def encode(subject, obj, qualifiers) -> str:
    parts = ([f"s:{subject}"] if subject else []) + ([f"o:{obj}"] if obj else [])
    return "\t".join(parts + sorted(f"{k}={v}" for k, v in qualifiers))


class StatementCanonicalizer:
    """Identity: the full statement first, then the main triple.  Proxy score: Jaccard similarity of the tokens."""

    fingerprint_family = "token_jaccard"
    policy = SimpleNamespace(label="statement")

    def __init__(self, use_qualifiers: bool = True):
        self.use_qualifiers = use_qualifiers
        self._serial = count()      # an incomplete statement identifies nothing, so its raw key equals no other key
        self.config_label = f"tokens=v1,qualifiers={use_qualifiers}"      # part of the contract hash

    def canonicalize(self, text: str):
        tokens = [t for t in text.split("\t") if t]
        if not self.use_qualifiers:
            tokens = [t for t in tokens if t[:2] in ("s:", "o:")]
        main = [t for t in tokens if t[:2] in ("s:", "o:")]
        key = "\t".join(main) if len(main) == 2 else None    # a missing field leaves no identity key
        full = "\t".join(tokens)
        return SimpleNamespace(raw=full if key else f"incomplete\t{next(self._serial)}\t{full}", inchikey=key, canonical_smiles=None,
                               fingerprint=frozenset(tokens))

    @staticmethod
    def tanimoto(a, b) -> float:
        x = len(a.fingerprint & b.fingerprint)
        return x / (len(a.fingerprint) + len(b.fingerprint) - x) if x else 0.0

    def bulk_tanimoto(self, items, query):
        return [self.tanimoto(a, query) for a in items]
