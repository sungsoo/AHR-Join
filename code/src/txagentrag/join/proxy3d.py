from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors
except Exception:  # pragma: no cover
    Chem = AllChem = rdMolDescriptors = None


@dataclass(frozen=True)
class Proxy3DResult:
    score: float
    candidate_conformers: int
    query_conformers: int


class USRCATProxy:
    """Deterministic multi-conformer 3D shape/pharmacophore proxy.

    The proxy canonicalizes atom ordering before ETKDGv3 embedding, generates a small fixed
    conformer ensemble, optionally MMFF-optimizes it, and returns the maximum USRCAT similarity
    across conformer pairs. It is intentionally an experimental proxy: conformer generation can
    fail and the score is not an identity oracle.
    """

    def __init__(self, *, n_conformers: int = 4, seed: int = 17, optimize: bool = True):
        self.n_conformers = max(1, int(n_conformers))
        self.seed = int(seed)
        self.optimize = bool(optimize)

    @property
    def available(self) -> bool:
        return Chem is not None and AllChem is not None and rdMolDescriptors is not None

    def descriptors(self, smiles: str) -> tuple[tuple[float, ...], ...]:
        if not self.available:
            return ()
        mol0 = Chem.MolFromSmiles(str(smiles or ""))
        if mol0 is None:
            return ()
        canonical = Chem.MolToSmiles(mol0, canonical=True, isomericSmiles=True)
        return self._descriptors_canonical(canonical)

    @lru_cache(maxsize=8192)
    def _descriptors_canonical(self, canonical: str) -> tuple[tuple[float, ...], ...]:
        out: list[tuple[float, ...]] = []
        for i in range(self.n_conformers):
            m = Chem.AddHs(Chem.MolFromSmiles(canonical))
            params = AllChem.ETKDGv3()
            params.randomSeed = self.seed + i * 104729
            params.useRandomCoords = False
            if AllChem.EmbedMolecule(m, params) != 0:
                continue
            if self.optimize:
                try:
                    AllChem.MMFFOptimizeMolecule(m, maxIters=100)
                except Exception:
                    pass
            try:
                out.append(tuple(float(x) for x in rdMolDescriptors.GetUSRCAT(m)))
            except Exception:
                continue
        return tuple(out)

    def compare(self, left_smiles: str, right_smiles: str) -> Proxy3DResult:
        a = self.descriptors(left_smiles)
        b = self.descriptors(right_smiles)
        if not a or not b:
            return Proxy3DResult(0.0, len(a), len(b))
        score = max(float(rdMolDescriptors.GetUSRScore(x, y)) for x in a for y in b)
        return Proxy3DResult(score, len(a), len(b))

    def similarity(self, left_smiles: str, right_smiles: str) -> float:
        return self.compare(left_smiles, right_smiles).score
