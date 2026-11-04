from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np

from .canonicalize import MoleculeCanonicalizer
from .models import JoinRecord


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    s = str(text or "")
    if len(s) < n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 1.0


@dataclass(frozen=True)
class RankingMetrics:
    name: str
    top1_accuracy: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    pairs_scored: int

    def as_dict(self) -> dict:
        return asdict(self)


class SupervisedERLinker:
    """Lightweight supervised ER control over chemistry + qualifier features.

    This is deliberately *not* branded as Splink/Dedupe.  It provides a strong reproducible
    learned-pair classifier in the frozen artifact when those external frameworks are unavailable.
    It is trained only from the supplied calibration pairs and uses a standard sklearn logistic
    regression model with feature scaling.
    """

    def __init__(self, *, random_state: int = 17):
        self.random_state = int(random_state)
        self.canon = MoleculeCanonicalizer()
        self.model = None

    def features(self, left: JoinRecord, right: JoinRecord) -> list[float]:
        lc = self.canon.canonicalize(left.representation)
        rc = self.canon.canonicalize(right.representation)
        ltxt = lc.canonical_smiles or lc.raw
        rtxt = rc.canonical_smiles or rc.raw
        fp = self.canon.tanimoto(lc, rc)
        canonical = float(bool(lc.inchikey and rc.inchikey and lc.inchikey == rc.inchikey))
        target = float(str(left.qualifiers.get("target", "")) == str(right.qualifiers.get("target", "")))
        measurement = float(str(left.qualifiers.get("measurement", "")) == str(right.qualifiers.get("measurement", "")))
        assay = float(str(left.qualifiers.get("assay", "")) == str(right.qualifiers.get("assay", "")))
        ngram = _jaccard(_char_ngrams(ltxt), _char_ngrams(rtxt))
        length_ratio = min(len(ltxt), len(rtxt)) / max(1, max(len(ltxt), len(rtxt)))
        return [canonical, target, measurement, assay, fp, ngram, length_ratio]

    def fit(self, pairs: Iterable[tuple[JoinRecord, JoinRecord, bool]]) -> "SupervisedERLinker":
        rows = list(pairs)
        if not rows:
            raise ValueError("at least one labeled pair is required")
        x = np.asarray([self.features(l, r) for l, r, _ in rows], dtype=float)
        y = np.asarray([int(bool(label)) for _, _, label in rows], dtype=int)
        if len(set(y.tolist())) < 2:
            raise ValueError("both positive and negative calibration pairs are required")
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                random_state=self.random_state,
                max_iter=2000,
                class_weight="balanced",
                solver="liblinear",
            ),
        )
        self.model.fit(x, y)
        return self

    def score(self, left: JoinRecord, right: JoinRecord) -> float:
        if self.model is None:
            raise RuntimeError("fit must be called before score")
        x = np.asarray([self.features(left, right)], dtype=float)
        return float(self.model.predict_proba(x)[0, 1])


class TfidfSemanticJoin:
    """Dependency-light SemBench-style textual semantic-similarity control.

    It serializes molecular representation plus qualifiers, fits a character n-gram TF-IDF
    index, and ranks candidates with cosine similarity.  It is a *local control*, not a
    reproduction of LOTUS, Sema, or any SemBench engine.
    """

    def __init__(self, *, include_qualifiers: bool = True):
        self.include_qualifiers = bool(include_qualifiers)
        self.canon = MoleculeCanonicalizer()
        self.vectorizer = None
        self.left: list[JoinRecord] = []
        self.matrix = None

    def serialize(self, r: JoinRecord) -> str:
        c = self.canon.canonicalize(r.representation)
        rep = c.canonical_smiles or c.raw
        if not self.include_qualifiers:
            return rep
        q = " ".join(f"{k}={v}" for k, v in sorted(r.qualifiers.items()) if v not in (None, ""))
        return f"molecule={rep} {q}".strip()

    def fit(self, left: list[JoinRecord]) -> "TfidfSemanticJoin":
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.left = list(left)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, norm="l2")
        self.matrix = self.vectorizer.fit_transform([self.serialize(r) for r in self.left])
        return self

    def rank(self, right: JoinRecord, *, top_k: int = 10, same_target: bool = True) -> list[tuple[float, JoinRecord]]:
        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("fit must be called before rank")
        from sklearn.metrics.pairwise import cosine_similarity
        q = self.vectorizer.transform([self.serialize(right)])
        scores = cosine_similarity(q, self.matrix)[0]
        target = str(right.qualifiers.get("target", ""))
        rows = []
        for score, left in zip(scores, self.left):
            if same_target and str(left.qualifiers.get("target", "")) != target:
                continue
            rows.append((float(score), left))
        rows.sort(key=lambda x: (-x[0], x[1].key))
        return rows[: max(1, int(top_k))]


def evaluate_ranker(name: str, score_fn, left: list[JoinRecord], right: list[JoinRecord]) -> RankingMetrics:
    top1 = r5 = r10 = 0
    rr = 0.0
    scored = 0
    for r in right:
        target = str(r.qualifiers.get("target", ""))
        candidates = [l for l in left if str(l.qualifiers.get("target", "")) == target]
        ranked = sorted(((float(score_fn(l, r)), l.key, l) for l in candidates), key=lambda x: (-x[0], x[1]))
        scored += len(ranked)
        ranks = [i for i, (_, _, l) in enumerate(ranked, start=1) if l.truth_key is not None and l.truth_key == r.truth_key]
        if not ranks:
            continue
        rank = min(ranks)
        top1 += int(rank <= 1); r5 += int(rank <= 5); r10 += int(rank <= 10); rr += 1.0 / rank
    n = max(1, len(right))
    return RankingMetrics(name, top1 / n, r5 / n, r10 / n, rr / n, scored)
