"""Platform-independent workload helpers (v2).

v1 and earlier produced randomized SMILES with ``Chem.MolToSmiles(doRandom=True)``. That call uses an
RDKit-internal random generator which the experiment seed does not control; on 2026-11-04 the same
pinned environment produced different right-relation strings on macOS arm64 and Linux x86_64
(seed 17: 122 vs 114 raw-identical aliases). v2 derives every randomized spelling from the experiment's
own ``random.Random`` stream instead: the atoms are renumbered with a seeded permutation and written
with ``canonical=False``, which is a deterministic graph traversal on every platform.
"""
from __future__ import annotations

import hashlib
import random
from typing import Iterable

from rdkit import Chem


def seeded_random_smiles(mol: "Chem.Mol", rng: random.Random, *, isomeric: bool = True) -> str:
    """Return a chemically equivalent, non-canonical SMILES chosen by ``rng`` (platform independent)."""
    order = list(range(mol.GetNumAtoms()))
    rng.shuffle(order)
    renumbered = Chem.RenumberAtoms(mol, order)
    return Chem.MolToSmiles(renumbered, canonical=False, isomericSmiles=isomeric)


def canonical_roundtrip_ok(original: str, alias: str) -> bool:
    """True when RDKit's isomeric canonical SMILES of ``alias`` equals that of ``original``."""
    a, b = Chem.MolFromSmiles(original), Chem.MolFromSmiles(alias)
    if a is None or b is None:
        return False
    return Chem.MolToSmiles(a, isomericSmiles=True) == Chem.MolToSmiles(b, isomericSmiles=True)


def records_sha256(*relations: Iterable) -> str:
    """SHA-256 over (key, representation, qualifiers, truth) of every record, in order."""
    h = hashlib.sha256()
    for rel in relations:
        for r in rel:
            q = ";".join(f"{k}={v}" for k, v in sorted(r.qualifiers.items()))
            h.update(f"{r.key}\t{r.representation}\t{q}\t{r.truth_key}\n".encode("utf-8"))
    return h.hexdigest()


# ---- v2 (D3): mixed representation-perturbation workload ---------------------------------------------
SALT_COUNTERIONS = (".Cl", ".OC(=O)C(F)(F)F", ".CS(=O)(=O)O", ".OC(=O)/C=C/C(=O)O")
_ACID = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
_AMINE = Chem.MolFromSmarts("[NX3;H2,H1;!$(N[C,S]=[O,S,N]);!$(N-a);!$(N#*);!$(N=*)]")


def _ik_block(m):
    try:
        return Chem.MolToInchiKey(m).split("-")[0]
    except Exception:
        return None


def perturb_charge(mol):
    """Deprotonate one carboxylic acid or protonate one aliphatic amine (formal-charge variant)."""
    for patt, delta in ((_ACID, -1), (_AMINE, +1)):
        hits = mol.GetSubstructMatches(patt)
        if not hits:
            continue
        rw = Chem.RWMol(mol)
        idx = hits[0][-1] if delta < 0 else hits[0][0]
        a = rw.GetAtomWithIdx(idx)
        a.SetFormalCharge(delta)
        a.SetNumExplicitHs(max(0, a.GetTotalNumHs() + delta)); a.SetNoImplicit(True)
        try:
            out = rw.GetMol(); Chem.SanitizeMol(out)
            return Chem.MolToSmiles(out)
        except Exception:
            continue
    return None


def perturb_tautomer(mol, rng: random.Random, max_tautomers: int = 16):
    """A tautomer whose InChIKey connectivity block differs (e.g. keto/enol, which standard InChI does not unify)."""
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize
        en = rdMolStandardize.TautomerEnumerator(); en.SetMaxTautomers(max_tautomers)
        base = _ik_block(mol)
        tauts = [t for t in en.Enumerate(mol) if _ik_block(t) not in (None, base)]
    except Exception:
        return None
    if not tauts:
        return None
    return Chem.MolToSmiles(tauts[rng.randrange(len(tauts))])


def mixed_alias(smiles: str, rng: random.Random):
    """Return (alias, family) for the mixed benchmark; families are chosen uniformly among applicable ones."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles, "raw"
    options = ["randomized", "salt"]
    if Chem.FindMolChiralCenters(mol, includeUnassigned=False):
        options.append("stereo_loss")
    charged = perturb_charge(mol)
    if charged is not None:
        options.append("charge")
    taut = perturb_tautomer(mol, rng)
    if taut is not None:
        options.append("tautomer")
    fam = options[rng.randrange(len(options))]
    if fam == "randomized":
        return seeded_random_smiles(mol, rng), fam
    if fam == "salt":
        return seeded_random_smiles(mol, rng) + SALT_COUNTERIONS[rng.randrange(len(SALT_COUNTERIONS))], fam
    if fam == "stereo_loss":
        m2 = Chem.Mol(mol); Chem.RemoveStereochemistry(m2)
        return Chem.MolToSmiles(m2, isomericSmiles=False), fam
    if fam == "charge":
        return charged, fam
    return taut, fam
