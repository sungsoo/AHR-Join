from __future__ import annotations

from dataclasses import dataclass
from collections import defaultdict
import math
import re

import numpy as np

from .canonicalize import MoleculeCanonicalizer
from .models import JoinRecord


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    s = re.sub(r"\s+", "", str(text or "").casefold())
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i+n] for i in range(len(s)-n+1)}


@dataclass(frozen=True)
class BlockingMetrics:
    name: str
    recall: float
    precision: float
    reduction_ratio: float
    mean_candidates: float
    pairs_emitted: int
    queries: int


class SparseSignatureBlocker:
    """Sparse signature blocker inspired by classical signature/inverted-index ER.

    This is an in-repo mechanism-level baseline, not the official P-Signature implementation.
    It indexes character n-grams of canonical molecular strings and optionally target tokens.
    """

    def __init__(self, *, ngram: int = 3, min_shared: int = 2, include_target: bool = True):
        self.ngram = int(ngram)
        self.min_shared = int(min_shared)
        self.include_target = bool(include_target)
        self.canonicalizer = MoleculeCanonicalizer()
        self._inv: dict[str, list[int]] = defaultdict(list)
        self._left: list[JoinRecord] = []

    def _tokens(self, r: JoinRecord) -> set[str]:
        c = self.canonicalizer.canonicalize(r.representation)
        text = c.canonical_smiles or c.raw
        toks = {f"s:{x}" for x in _char_ngrams(text, self.ngram)}
        if self.include_target:
            t = r.qualifiers.get("target")
            if t:
                toks.add(f"t:{str(t).casefold()}")
        return toks

    def fit(self, left: list[JoinRecord]) -> "SparseSignatureBlocker":
        self._left = list(left)
        self._inv = defaultdict(list)
        for i, r in enumerate(self._left):
            for tok in self._tokens(r):
                self._inv[tok].append(i)
        return self

    def candidates(self, query: JoinRecord, *, top_k: int = 20) -> list[JoinRecord]:
        votes: dict[int, int] = defaultdict(int)
        for tok in self._tokens(query):
            for i in self._inv.get(tok, ()): votes[i] += 1
        ranked = sorted(
            ((v, i) for i, v in votes.items() if v >= self.min_shared),
            key=lambda x: (-x[0], self._left[x[1]].key),
        )
        return [self._left[i] for _, i in ranked[:top_k]]


class DenseDescriptorBlocker:
    """Training-free dense blocker over normalized RDKit descriptors.

    This baseline plays the role of a dense ER blocker without claiming to reproduce UniBlocker.
    It is deliberately dependency-light and deterministic for the artifact.  The paper compares
    mechanisms and cites UniBlocker separately as the stronger learned dense-blocking reference.
    """

    def __init__(self, *, include_target: bool = True):
        self.include_target = bool(include_target)
        self.canonicalizer = MoleculeCanonicalizer()
        self._left: list[JoinRecord] = []
        self._X: np.ndarray | None = None

    @staticmethod
    def _descriptor_vector(smiles: str) -> np.ndarray:
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, Lipinski
            m = Chem.MolFromSmiles(smiles)
            if m is None: raise ValueError
            vals = [
                Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                float(Lipinski.NumHDonors(m)), float(Lipinski.NumHAcceptors(m)),
                float(Lipinski.NumRotatableBonds(m)), float(m.GetNumHeavyAtoms()),
                float(Chem.GetSSSR(m)),
            ]
            return np.asarray(vals, dtype=np.float64)
        except Exception:
            return np.zeros(8, dtype=np.float64)

    def fit(self, left: list[JoinRecord]) -> "DenseDescriptorBlocker":
        self._left = list(left)
        X = np.vstack([self._descriptor_vector(r.representation) for r in self._left])
        mu = X.mean(axis=0); sd = X.std(axis=0); sd[sd < 1e-9] = 1.0
        self._mu, self._sd = mu, sd
        self._X = (X - mu) / sd
        return self

    def candidates(self, query: JoinRecord, *, top_k: int = 20) -> list[JoinRecord]:
        if self._X is None or not self._left: return []
        q = (self._descriptor_vector(query.representation) - self._mu) / self._sd
        d = np.sum((self._X - q[None, :]) ** 2, axis=1)
        idx = np.argsort(d, kind="stable")
        if self.include_target and query.qualifiers.get("target"):
            t = str(query.qualifiers["target"]).casefold()
            idx = np.asarray([i for i in idx if str(self._left[int(i)].qualifiers.get("target", "")).casefold() == t], dtype=int)
        return [self._left[int(i)] for i in idx[:top_k]]


def evaluate_blocker(blocker, left: list[JoinRecord], right: list[JoinRecord], *, top_k: int = 20) -> BlockingMetrics:
    blocker.fit(left)
    tp = emitted = 0
    for q in right:
        cand = blocker.candidates(q, top_k=top_k)
        emitted += len(cand)
        if q.truth_key is not None and any(c.truth_key == q.truth_key for c in cand): tp += 1
    recall = tp / len(right) if right else 0.0
    precision = tp / emitted if emitted else 0.0
    logical = len(left) * len(right)
    reduction = 1.0 - emitted / logical if logical else 0.0
    return BlockingMetrics(blocker.__class__.__name__, recall, precision, reduction, emitted / max(1, len(right)), emitted, len(right))

class DenseNgramBlocker:
    """Training-free dense text blocker using char n-gram TF-IDF + SVD.

    This provides a stronger dense ER baseline than hand descriptors while remaining CPU-only and
    reproducible. It is not UniBlocker and must not be reported as such.
    """
    def __init__(self, *, n_components: int = 32, include_target: bool = True):
        self.n_components = int(n_components); self.include_target = bool(include_target)
        self.canonicalizer=MoleculeCanonicalizer(); self._left=[]; self._vec=None; self._svd=None; self._X=None
    def _text(self,r:JoinRecord)->str:
        c=self.canonicalizer.canonicalize(r.representation)
        s=c.canonical_smiles or c.raw
        t=str(r.qualifiers.get('target','')) if self.include_target else ''
        return f"{s} target={t}"
    def fit(self,left:list[JoinRecord])->"DenseNgramBlocker":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize
        self._left=list(left); texts=[self._text(r) for r in self._left]
        self._vec=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=1,sublinear_tf=True)
        X=self._vec.fit_transform(texts)
        k=max(1,min(self.n_components,X.shape[0]-1 if X.shape[0]>1 else 1,X.shape[1]-1 if X.shape[1]>1 else 1))
        if min(X.shape)>1 and k>=1:
            self._svd=TruncatedSVD(n_components=k,random_state=17)
            Z=self._svd.fit_transform(X)
        else:
            self._svd=None; Z=X.toarray()
        self._X=normalize(Z)
        return self
    def candidates(self,query:JoinRecord,*,top_k:int=20)->list[JoinRecord]:
        if self._vec is None or self._X is None:return []
        from sklearn.preprocessing import normalize
        q=self._vec.transform([self._text(query)])
        z=self._svd.transform(q) if self._svd is not None else q.toarray()
        z=normalize(z)[0]
        sims=self._X @ z
        idx=np.argsort(-sims,kind='stable')
        return [self._left[int(i)] for i in idx[:top_k]]
