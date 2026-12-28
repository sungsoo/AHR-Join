#!/usr/bin/env python3
"""Descriptive check on differences that nobody generated. Not planned in advance; no hypothesis is tested.

Two records are the same if they carry the same PubChem compound identifier (CID). The CID was assigned by PubChem and is
not used by the join. Queries are (a) the second structure string of every CID that occurs with two strings in the
BindingDB K_d file and (b) every DAVIS molecule. The left side holds one string per CID of the BindingDB file. There is no
block: every query is compared with the whole collection.

    python experiments/key_baselines/run_natural_pairs.py --data DIR --out results/key_baselines/natural_pairs.json
"""
import argparse, csv, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from txagentrag.join.canonicalize import CanonicalizationPolicy, MoleculeCanonicalizer  # noqa: E402

csv.field_size_limit(10**9)
ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()


def load(name):
    d = {}
    for r in csv.DictReader((a.data / name).open()):
        d.setdefault(str(int(float(r["Drug_ID"]))), []).append(r["Drug"])
    return {k: list(dict.fromkeys(v)) for k, v in d.items()}


bdb, dav = load("BindingDB_Kd.csv"), load("DAVIS.csv")
mc = MoleculeCanonicalizer()
left = {c: v[0] for c, v in bdb.items()}
canon = {c: mc.canonicalize(s) for c, s in left.items()}
taut = {c: mc.tautomer_key(s) for c, s in left.items()}
ids = list(left); fps = [canon[c] for c in ids]
queries = [("within BindingDB", c, v[1]) for c, v in bdb.items() if len(v) > 1] + [("DAVIS to BindingDB", c, v[0]) for c, v in dav.items()]
index = {n: {} for n in ("string", "inchikey", "smiles", "connectivity", "tautomer")}


def keys(s, m, t):
    ik = m.inchikey
    return {"string": s, "inchikey": ik, "smiles": m.canonical_smiles, "connectivity": ik.split("-")[0] if ik else None, "tautomer": t}


for c in ids:
    for n, k in keys(left[c], canon[c], taut[c]).items():
        if k:
            index[n].setdefault(k, []).append(c)
rows = []
for src, cid, s in queries:
    m = mc.canonicalize(s); hit = {}
    for n, k in keys(s, m, mc.tautomer_key(s)).items():
        g = index[n].get(k, []) if k else []
        hit[n] = "partner" if g == [cid] else "none" if not g else "ambiguous" if cid in g else "other"
    sims = np.array([mc.tanimoto(m, f) for f in fps]); row = {"source": src, "cid": cid, "has_partner": cid in left, "query": s, "keys": hit}
    if cid in left:
        i = ids.index(cid); row |= {"partner": left[cid], "same_string": s == left[cid], "similarity": float(sims[i]), "rank": int((sims > sims[i]).sum() + 1)}
    row["exact"] = next((hit[n] for n in ("string", "inchikey", "smiles") if hit[n] in ("partner", "other")), "residual")
    rows.append(row)
out = {}
for src in dict.fromkeys(r["source"] for r in rows):
    q = [r for r in rows if r["source"] == src]; p = [r for r in q if r["has_partner"]]; res = [r for r in p if r["exact"] == "residual"]
    out[src] = {"queries": len(q), "with_partner": len(p), "different_string": sum(not r["same_string"] for r in p), "exact_correct": sum(r["exact"] == "partner" for r in p),
                "exact_wrong": sum(r["exact"] == "other" for r in q), "residual_with_partner": len(res), "residual_all": sum(r["exact"] == "residual" for r in q),
                "residual_tautomer_key": sum(r["keys"]["tautomer"] == "partner" for r in res), "residual_connectivity": sum(r["keys"]["connectivity"] == "partner" for r in res),
                "residual_connectivity_any": sum(r["keys"]["connectivity"] in ("partner", "ambiguous") for r in res), "residual_tautomer_any": sum(r["keys"]["tautomer"] in ("partner", "ambiguous") for r in res),
                "residual_rank1": sum(r["rank"] == 1 for r in res), "residual_top3": sum(r["rank"] <= 3 for r in res), "ranks": sorted(r["rank"] for r in res),
                "similarities": sorted(round(r["similarity"], 2) for r in res)}
a.out.write_text(json.dumps({"collection": len(ids), "summary": out, "rows": rows}, indent=1))
print(json.dumps(out, indent=1))
for r in rows:
    if r["has_partner"] and r["exact"] != "partner":
        print(r["exact"], r["rank"], round(r["similarity"], 2), r["keys"], r["query"][:70], "|", r["partner"][:70])
