from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from hashlib import blake2b
from math import ceil, log

from .canonicalize import MoleculeCanonicalizer
from .models import JoinRecord


def _tokens(text: str, n: int = 3) -> set[str]:
    s = str(text or "")
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i+n] for i in range(len(s)-n+1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    u = a | b
    return len(a & b) / len(u) if u else 1.0


@dataclass(frozen=True)
class SimilarityJoinMetrics:
    name: str
    candidate_recall: float
    candidate_precision: float
    emitted_pairs: int
    logical_pairs: int
    pair_reduction: float
    mean_candidates: float

    def as_dict(self):
        return asdict(self)


class PPJoinStyleBlocker:
    """Dependency-light PPJoin-style prefix blocker over canonical-SMILES q-grams.

    This is *not* the official PPJoin implementation.  It reproduces the central prefix-filtering
    mechanism: tokens are globally ordered by increasing frequency, each record indexes the prefix
    implied by a Jaccard threshold, and candidates are verified by exact token-set Jaccard.
    """

    def __init__(self, *, threshold: float = 0.55, qgram: int = 3, include_target: bool = True):
        if not (0 < threshold <= 1):
            raise ValueError("threshold must be in (0,1]")
        self.threshold = float(threshold)
        self.qgram = int(qgram)
        self.include_target = bool(include_target)
        self.canon = MoleculeCanonicalizer()
        self.left: list[JoinRecord] = []
        self.sets: list[set[str]] = []
        self.order: dict[str, tuple[int, str]] = {}
        self.inv: dict[tuple[str, str], list[int]] = defaultdict(list)

    def _set(self, r: JoinRecord) -> set[str]:
        c = self.canon.canonicalize(r.representation)
        return _tokens(c.canonical_smiles or c.raw, self.qgram)

    def _block(self, r: JoinRecord) -> str:
        return str(r.qualifiers.get("target", "*")) if self.include_target else "*"

    def _prefix(self, toks: set[str]) -> list[str]:
        ordered = sorted(toks, key=lambda t: self.order.get(t, (10**9, t)))
        # Standard prefix-filter intuition for Jaccard: keep n-ceil(tau*n)+1 tokens.
        plen = max(1, len(ordered) - int(ceil(self.threshold * len(ordered))) + 1)
        return ordered[:plen]

    def fit(self, left: list[JoinRecord]):
        self.left = list(left)
        self.sets = [self._set(r) for r in self.left]
        freq = Counter(t for s in self.sets for t in s)
        self.order = {t: (freq[t], t) for t in freq}
        self.inv = defaultdict(list)
        for i, (r, toks) in enumerate(zip(self.left, self.sets)):
            b = self._block(r)
            for tok in self._prefix(toks):
                self.inv[(b, tok)].append(i)
        return self

    def candidates(self, query: JoinRecord, *, top_k: int = 20) -> list[JoinRecord]:
        qset = self._set(query); b = self._block(query)
        ids = set()
        for tok in self._prefix(qset):
            ids.update(self.inv.get((b, tok), ()))
        ranked = []
        for i in ids:
            sim = _jaccard(self.sets[i], qset)
            if sim >= self.threshold:
                ranked.append((sim, self.left[i].key, i))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [self.left[i] for _, _, i in ranked[:top_k]]


class MinHashLSHBlocker:
    """Small deterministic MinHash-LSH blocker used as a mechanism-level set-similarity baseline."""

    def __init__(self, *, qgram: int = 3, num_perm: int = 64, bands: int = 16, include_target: bool = True):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.qgram = int(qgram); self.num_perm = int(num_perm); self.bands = int(bands)
        self.rows = self.num_perm // self.bands; self.include_target = bool(include_target)
        self.canon = MoleculeCanonicalizer(); self.left=[]; self.sets=[]; self.buckets=defaultdict(list)

    def _set(self, r: JoinRecord) -> set[str]:
        c=self.canon.canonicalize(r.representation)
        return _tokens(c.canonical_smiles or c.raw, self.qgram)

    def _block(self, r: JoinRecord) -> str:
        return str(r.qualifiers.get("target", "*")) if self.include_target else "*"

    def _sig(self, toks: set[str]) -> tuple[int, ...]:
        if not toks:
            return tuple([2**64-1] * self.num_perm)
        out=[]
        for p in range(self.num_perm):
            salt=p.to_bytes(4,'little')
            out.append(min(int.from_bytes(blake2b(t.encode('utf-8')+salt,digest_size=8).digest(),'little') for t in toks))
        return tuple(out)

    def _bandkeys(self, sig: tuple[int,...]):
        for b in range(self.bands):
            a=b*self.rows; yield b, sig[a:a+self.rows]

    def fit(self,left:list[JoinRecord]):
        self.left=list(left); self.sets=[self._set(r) for r in self.left]; self.buckets=defaultdict(list)
        for i,(r,toks) in enumerate(zip(self.left,self.sets)):
            sig=self._sig(toks); block=self._block(r)
            for b,chunk in self._bandkeys(sig): self.buckets[(block,b,chunk)].append(i)
        return self

    def candidates(self,query:JoinRecord,*,top_k:int=20)->list[JoinRecord]:
        qset=self._set(query); sig=self._sig(qset); block=self._block(query); ids=set()
        for b,chunk in self._bandkeys(sig): ids.update(self.buckets.get((block,b,chunk),()))
        ranked=[(_jaccard(self.sets[i],qset),self.left[i].key,i) for i in ids]
        ranked.sort(key=lambda x:(-x[0],x[1]))
        return [self.left[i] for _,_,i in ranked[:top_k]]


class FellegiSunterLinker:
    """Small auditable Fellegi-Sunter-style probabilistic record-linkage baseline.

    It estimates m/u probabilities with Laplace smoothing from labeled calibration pairs and scores
    binary agreement features.  It is intentionally transparent and is not a substitute for a full
    modern probabilistic-ER system.
    """

    FEATURES = ("canonical", "target", "assay", "fp_hi")

    def __init__(self, *, fp_threshold: float = 0.75, smoothing: float = 1.0):
        self.fp_threshold=float(fp_threshold); self.smoothing=float(smoothing); self.canon=MoleculeCanonicalizer()
        self.m={}; self.u={}; self.cutoff=0.0

    def features(self,l:JoinRecord,r:JoinRecord)->dict[str,int]:
        lc=self.canon.canonicalize(l.representation); rc=self.canon.canonicalize(r.representation)
        can=int(bool(lc.inchikey and rc.inchikey and lc.inchikey==rc.inchikey))
        fp=self.canon.tanimoto(lc,rc)
        return {
            "canonical":can,
            "target":int(str(l.qualifiers.get('target',''))==str(r.qualifiers.get('target',''))),
            "assay":int(str(l.qualifiers.get('assay',''))==str(r.qualifiers.get('assay',''))),
            "fp_hi":int(fp>=self.fp_threshold),
        }

    def fit(self,pairs:list[tuple[JoinRecord,JoinRecord,bool]]):
        pos=[x for x in pairs if x[2]]; neg=[x for x in pairs if not x[2]]; s=self.smoothing
        for f in self.FEATURES:
            mp=sum(self.features(l,r)[f] for l,r,_ in pos); up=sum(self.features(l,r)[f] for l,r,_ in neg)
            self.m[f]=(mp+s)/(len(pos)+2*s) if pos else .5
            self.u[f]=(up+s)/(len(neg)+2*s) if neg else .5
        # Midpoint between observed positive/negative score centroids when both exist.
        ps=[self.score(l,r) for l,r,_ in pos]; ns=[self.score(l,r) for l,r,_ in neg]
        self.cutoff=((sum(ps)/len(ps))+(sum(ns)/len(ns)))/2 if ps and ns else 0.0
        return self

    def score(self,l:JoinRecord,r:JoinRecord)->float:
        f=self.features(l,r); total=0.0; eps=1e-12
        for k in self.FEATURES:
            m=min(max(self.m.get(k,.5),eps),1-eps); u=min(max(self.u.get(k,.5),eps),1-eps)
            total += log(m/u) if f[k] else log((1-m)/(1-u))
        return total

    def predict(self,l:JoinRecord,r:JoinRecord)->bool:
        return self.score(l,r)>=self.cutoff


def evaluate_candidate_blocker(blocker, left:list[JoinRecord], right:list[JoinRecord], *, top_k:int=20)->SimilarityJoinMetrics:
    blocker.fit(left); emitted=0; tp=0
    for r in right:
        c=blocker.candidates(r,top_k=top_k); emitted += len(c)
        tp += int(any(x.truth_key is not None and x.truth_key==r.truth_key for x in c))
    logical=len(left)*len(right)
    return SimilarityJoinMetrics(
        blocker.__class__.__name__, tp/len(right) if right else 0.0,
        tp/emitted if emitted else 0.0, emitted, logical,
        1-emitted/logical if logical else 0.0, emitted/max(1,len(right))
    )
