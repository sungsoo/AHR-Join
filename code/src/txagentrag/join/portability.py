from __future__ import annotations

from dataclasses import asdict, dataclass
import shutil
import subprocess

from .canonicalize import MoleculeCanonicalizer


@dataclass(frozen=True)
class ToolkitCanonicalizationResult:
    input_smiles: str
    rdkit_canonical: str | None
    openbabel_canonical: str | None
    exact_string_agreement: bool | None
    rdkit_inchikey: str | None
    openbabel_available: bool
    note: str = ""


def _openbabel_canonical(smiles: str) -> tuple[str | None, bool, str]:
    """Return OpenBabel canonical SMILES when an installed obabel executable is available."""
    exe = shutil.which("obabel")
    if exe is None:
        return None, False, "OpenBabel executable not installed in this environment"
    proc = subprocess.run(
        [exe, "-ismi", "-ocan"],
        input=(smiles + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        return None, True, proc.stderr.decode("utf-8", errors="replace").strip()
    text = proc.stdout.decode("utf-8", errors="replace").strip().split()
    return (text[0] if text else None), True, ""


def compare_rdkit_openbabel(smiles: list[str]) -> list[ToolkitCanonicalizationResult]:
    """Optional cross-toolkit parity harness.

    Missing OpenBabel is reported explicitly rather than silently substituting another toolkit.
    String agreement is intentionally descriptive: canonical SMILES strings from two toolkits need
    not be byte-identical to denote the same molecular graph.
    """
    rd = MoleculeCanonicalizer()
    out = []
    for s in smiles:
        rc = rd.canonicalize(s)
        ob, available, note = _openbabel_canonical(s)
        agree = None if not available or ob is None or rc.canonical_smiles is None else (ob == rc.canonical_smiles)
        out.append(
            ToolkitCanonicalizationResult(
                s,
                rc.canonical_smiles,
                ob,
                agree,
                rc.inchikey,
                available,
                note,
            )
        )
    return out


def portability_report(smiles: list[str]) -> dict:
    rows = compare_rdkit_openbabel(smiles)
    available = any(r.openbabel_available for r in rows)
    comparable = [r for r in rows if r.exact_string_agreement is not None]
    return {
        "openbabel_available": available,
        "n": len(rows),
        "comparable": len(comparable),
        "exact_canonical_string_agreement": (
            sum(bool(r.exact_string_agreement) for r in comparable) / len(comparable)
            if comparable
            else None
        ),
        "rows": [asdict(r) for r in rows],
        "claim_boundary": (
            "No cross-toolkit parity number is claimed when OpenBabel is unavailable; the artifact "
            "records the missing dependency rather than fabricating a comparison."
        ),
    }
