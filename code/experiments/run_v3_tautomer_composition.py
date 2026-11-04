#!/usr/bin/env python3
"""v3: classify the tautomer family of the mixed benchmark by the functional-group change it introduces."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem

from run_bindingdb_ahr_join import load_benchmark
from run_v2_mixed_benchmark import build_mixed

P = {k: Chem.MolFromSmarts(v) for k, v in {
    "enol": "[CX3]=[CX3][OX2H1]", "ketone": "[#6][CX3](=O)[#6]", "aldehyde_or_ketone_CH": "[CX3H1,CX3](=O)[CX4,CX3]",
    "imidic": "[NX2]=[CX3][OX2H1]", "amide": "[NX3][CX3]=[OX1]",
    "enamine": "[NX3][CX3]=[CX3]", "imine": "[CX3]=[NX2]",
    "arom_OH": "[OX2H1]c", "arom_one": "O=c", "nH": "[nH]",
}.items()}


def counts(m):
    return {k: len(m.GetSubstructMatches(p)) for k, p in P.items()}


def classify(orig, alias):
    a, b = counts(orig), counts(alias)
    d = {k: b[k] - a[k] for k in P}
    if d["imidic"] != 0 or (d["amide"] != 0 and d["imine"] != 0):
        return "amide/imidic acid"
    if (d["arom_OH"] != 0 or d["arom_one"] != 0):
        return "lactam/lactim (heteroaromatic)"
    if d["enol"] != 0:
        return "keto/enol"
    if d["enamine"] != 0 or d["imine"] != 0:
        return "imine/enamine"
    if d["nH"] != 0 or a["nH"] or b["nH"]:
        return "heteroaromatic NH shift"
    return "other"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 17, 23, 31, 47])
    a = ap.parse_args()
    c = Counter(); n = 0
    for s in a.seeds:
        df = load_benchmark(a.data, top_targets=20, per_target=60, seed=s)
        left, right, _ = build_mixed(df, s, 0.12)
        lt = {l.truth_key: l for l in left}
        for r in right:
            if r.payload.get("family") == "tautomer" and not r.payload.get("negative") and r.truth_key in lt:
                o, al = Chem.MolFromSmiles(lt[r.truth_key].representation), Chem.MolFromSmiles(r.representation)
                if o is not None and al is not None:
                    c[classify(o, al)] += 1; n += 1
    out = {"seeds": a.seeds, "tautomer_queries": n, "classes": dict(c), "shares": {k: v / n for k, v in c.items()}}
    a.output.write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
