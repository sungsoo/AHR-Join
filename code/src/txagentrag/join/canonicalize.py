from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator, MACCSkeys
    from rdkit.Chem.MolStandardize import rdMolStandardize
except Exception:  # pragma: no cover - optional dependency
    Chem = None
    DataStructs = None
    rdFingerprintGenerator = None
    MACCSkeys = None
    rdMolStandardize = None


@dataclass(frozen=True)
class CanonicalizationPolicy:
    """Auditable chemical standardization policy.

    The default is intentionally conservative: select the largest fragment (the behavior used by
    v2), preserve formal charge/tautomer state, and preserve stereochemistry.  Scientific users can
    explicitly enable charge neutralization or tautomer canonicalization, or fail closed on
    multi-fragment records when a mixture/co-former may be scientifically meaningful.
    """

    fragment_policy: str = "largest"  # largest | keep | reject_multifragment
    neutralize: bool = False
    canonicalize_tautomer: bool = False
    preserve_stereo: bool = True

    def __post_init__(self) -> None:
        if self.fragment_policy not in {"largest", "keep", "reject_multifragment"}:
            raise ValueError(f"unsupported fragment_policy={self.fragment_policy!r}")

    @property
    def label(self) -> str:
        bits = [self.fragment_policy]
        if self.neutralize:
            bits.append("neutralize")
        if self.canonicalize_tautomer:
            bits.append("tautomer")
        bits.append("stereo" if self.preserve_stereo else "nostereo")
        return "+".join(bits)


@dataclass(frozen=True)
class CanonicalMolecule:
    raw: str
    canonical_smiles: str | None
    inchikey: str | None
    fingerprint: object | None
    n_fragments: int = 0
    policy_label: str = ""
    warning: str | None = None


class MoleculeCanonicalizer:
    """Deterministic molecule normalization used before semantic escalation.

    The policy is explicit because salts, protonation, tautomers, mixtures, and stereochemistry are
    not mere parsing details in drug discovery.  AHR-Join therefore records/controls these semantics
    instead of silently normalizing every representation into a single identity regime.
    """

    def __init__(
        self,
        *,
        radius: int = 2,
        n_bits: int = 2048,
        use_chirality: bool | None = None,
        policy: CanonicalizationPolicy | None = None,
        fingerprint_family: str = "morgan",
    ):
        self.radius = radius
        self.n_bits = n_bits
        self.fingerprint_family = fingerprint_family
        if fingerprint_family not in {"morgan", "maccs", "rdkit"}:
            raise ValueError(f"unsupported fingerprint_family={fingerprint_family!r}")
        base = policy or CanonicalizationPolicy()
        if use_chirality is not None and use_chirality != base.preserve_stereo:
            base = CanonicalizationPolicy(
                fragment_policy=base.fragment_policy,
                neutralize=base.neutralize,
                canonicalize_tautomer=base.canonicalize_tautomer,
                preserve_stereo=use_chirality,
            )
        self.policy = base
        self.use_chirality = base.preserve_stereo
        self._gen = None
        if rdFingerprintGenerator is not None:
            self._gen = rdFingerprintGenerator.GetMorganGenerator(
                radius=radius,
                fpSize=n_bits,
                includeChirality=self.use_chirality,
            )
        self._uncharger = rdMolStandardize.Uncharger() if rdMolStandardize is not None else None
        self._tautomer = rdMolStandardize.TautomerEnumerator() if rdMolStandardize is not None else None

    @property
    def config_label(self) -> str:
        """Everything outside the contract that changes a score or a key."""
        version = "none"
        if Chem is not None:
            from rdkit import __version__ as version
        return f"radius={self.radius};bits={self.n_bits};chirality={self.use_chirality};rdkit={version}"

    def tautomer_key(self, text: str) -> str | None:
        """Tautomer-canonical identity key: largest fragment, uncharged, RDKit canonical tautomer, no stereo."""
        cache = self.__dict__.setdefault("_tautomer_keys", {})
        if text not in cache:
            cache[text] = self._tautomer_key(text)
        return cache[text]

    def _tautomer_key(self, text: str) -> str | None:
        if not self.available or self._tautomer is None or not text:
            return None
        mol = Chem.MolFromSmiles(str(text).strip())
        if mol is None:
            return None
        try:
            frags = Chem.GetMolFrags(mol, asMols=True)
            mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
            mol = Chem.Mol(self._tautomer.Canonicalize(self._uncharger.uncharge(mol)))
            Chem.RemoveStereochemistry(mol)
            return Chem.MolToSmiles(mol)
        except Exception:
            return None

    @property
    def available(self) -> bool:
        return Chem is not None and self._gen is not None

    def canonicalize(self, text: str) -> CanonicalMolecule:
        raw = str(text or "").strip()
        label = self.policy.label
        if not self.available or not raw:
            return CanonicalMolecule(raw, None, None, None, 0, label, "rdkit_unavailable_or_empty")
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return CanonicalMolecule(raw, None, None, None, 0, label, "invalid_smiles")

        warning = None
        try:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        except Exception:
            frags = (mol,)
        n_fragments = len(frags)
        if n_fragments > 1:
            if self.policy.fragment_policy == "reject_multifragment":
                return CanonicalMolecule(
                    raw, None, None, None, n_fragments, label, "multifragment_rejected"
                )
            if self.policy.fragment_policy == "largest":
                mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
                warning = "largest_fragment_selected"
            # keep: retain the original disconnected molecular graph.

        if self.policy.neutralize and self._uncharger is not None:
            try:
                mol = self._uncharger.uncharge(mol)
            except Exception:
                warning = warning or "neutralization_failed"

        if self.policy.canonicalize_tautomer and self._tautomer is not None:
            # RDKit tautomer canonicalization may discard stereochemical annotations in some
            # molecules.  In the conservative scientific default, do not let tautomer handling
            # silently collapse an assigned stereocenter.
            has_assigned_stereo = False
            if self.policy.preserve_stereo:
                try:
                    has_assigned_stereo = any(
                        tag != Chem.ChiralType.CHI_UNSPECIFIED
                        for tag in (a.GetChiralTag() for a in mol.GetAtoms())
                    )
                except Exception:
                    has_assigned_stereo = False
            if has_assigned_stereo:
                warning = warning or "tautomer_skipped_to_preserve_stereo"
            else:
                try:
                    mol = self._tautomer.Canonicalize(mol)
                except Exception:
                    warning = warning or "tautomer_canonicalization_failed"

        if not self.policy.preserve_stereo:
            mol = Chem.Mol(mol)
            Chem.RemoveStereochemistry(mol)

        canonical = Chem.MolToSmiles(
            mol, canonical=True, isomericSmiles=self.policy.preserve_stereo
        )
        try:
            inchikey = Chem.MolToInchiKey(mol)
        except Exception:
            inchikey = None
        if self.fingerprint_family == "morgan":
            fp = self._gen.GetFingerprint(mol)
        elif self.fingerprint_family == "maccs":
            fp = MACCSkeys.GenMACCSKeys(mol)
        else:
            fp = Chem.RDKFingerprint(mol, fpSize=self.n_bits)
        return CanonicalMolecule(raw, canonical, inchikey, fp, n_fragments, label, warning)

    @staticmethod
    def tanimoto(a: CanonicalMolecule, b: CanonicalMolecule) -> float:
        if DataStructs is None or a.fingerprint is None or b.fingerprint is None:
            return 1.0 if a.raw == b.raw and a.raw else 0.0
        return float(DataStructs.TanimotoSimilarity(a.fingerprint, b.fingerprint))

    @staticmethod
    def bulk_tanimoto(
        candidates: Iterable[CanonicalMolecule], query: CanonicalMolecule
    ) -> list[float]:
        """Vectorized RDKit similarity where possible, with a deterministic fallback."""
        candidates = list(candidates)
        if DataStructs is None or query.fingerprint is None:
            return [MoleculeCanonicalizer.tanimoto(c, query) for c in candidates]
        if any(c.fingerprint is None for c in candidates):
            return [MoleculeCanonicalizer.tanimoto(c, query) for c in candidates]
        return [
            float(x)
            for x in DataStructs.BulkTanimotoSimilarity(
                query.fingerprint, [c.fingerprint for c in candidates]
            )
        ]
