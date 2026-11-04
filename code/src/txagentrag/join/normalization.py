from __future__ import annotations
from dataclasses import dataclass

_UNIT_FACTORS = {
    "m": 1e9, "mm": 1e6, "um": 1e3, "µm": 1e3, "nm": 1.0, "pm": 1e-3,
}
_ASSAY_ALIASES = {
    "binding": "binding", "binding assay": "binding", "biochemical": "binding",
    "functional": "functional", "functional assay": "functional", "cell-based": "functional",
}
_SPECIES_ALIASES = {
    "human": "homo sapiens", "homo sapiens": "homo sapiens", "9606": "homo sapiens",
    "mouse": "mus musculus", "mus musculus": "mus musculus", "10090": "mus musculus",
    "rat": "rattus norvegicus", "rattus norvegicus": "rattus norvegicus", "10116": "rattus norvegicus",
}

@dataclass(frozen=True)
class NormalizationPolicy:
    normalize_units: bool = True
    normalize_assay: bool = True
    normalize_species: bool = True


def normalize_qualifiers(q: dict, policy: NormalizationPolicy | None = None) -> dict[str, str]:
    p = policy or NormalizationPolicy()
    out = {str(k): str(v) for k, v in q.items() if v not in (None, "")}
    if p.normalize_assay and "assay" in out:
        out["assay"] = _ASSAY_ALIASES.get(out["assay"].strip().casefold(), out["assay"].strip().casefold())
    if p.normalize_species:
        key = "organism" if "organism" in out else ("species" if "species" in out else None)
        if key:
            out[key] = _SPECIES_ALIASES.get(out[key].strip().casefold(), out[key].strip().casefold())
    if p.normalize_units and "value" in out and "unit" in out:
        try:
            u = out["unit"].strip().casefold()
            if u in _UNIT_FACTORS:
                out["value_nm"] = f"{float(out['value']) * _UNIT_FACTORS[u]:.12g}"
                out["unit"] = "nm"
        except Exception:
            out["normalization_warning"] = "unit_parse_failed"
    return out
