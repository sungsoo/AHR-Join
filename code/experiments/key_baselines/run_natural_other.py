#!/usr/bin/env python3
"""The DAVIS molecules whose PubChem identifier is missing from the BindingDB K_d file: which entry does each key propose?

Same collection as run_natural_pairs.py (one string per identifier, no block). For every entry that a key proposes the script
gives the similarity and the rank among all entries, with the fingerprint of the paper and with that of the heavy-atom graph
without bond orders. Descriptive, asked for in review. The proposals are candidates: whether two entries are the same compound
is judged in the supplement from the structures and is not decided here.

    python run_natural_other.py --data DIR --out natural_other.json
"""
import argparse, csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "src"), str(HERE.parent / "s_confirm/code")]
from run_s_confirm import skeleton, skeleton_print, _canonicalize  # noqa: E402
from txagentrag.join.canonicalize import MoleculeCanonicalizer  # noqa: E402

csv.field_size_limit(10**9)


def load(path):
    d = {}
    for r in csv.DictReader(path.open()):
        d.setdefault(str(int(float(r["Drug_ID"]))), r["Drug"])
    return d


def describe(s):
    """keys and both fingerprints of one structure"""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*"); mc = MoleculeCanonicalizer(); c = _canonicalize(mc, s); ik = c.inchikey
    return {"inchikey": ik, "connectivity": (ik or "").split("-")[0], "tautomer": mc.tautomer_key(s), "skeleton": skeleton(s)}, c, skeleton_print(mc, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    bdb, dav, mc = load(a.data / "BindingDB_Kd.csv"), load(a.data / "DAVIS.csv"), MoleculeCanonicalizer(); ids, index, rows = list(bdb), {}, []
    missing = [c for c in dav if c not in bdb]
    with ProcessPoolExecutor(8) as ex:
        *left, = ex.map(describe, [bdb[c] for c in ids], chunksize=50); right = list(ex.map(describe, [dav[c] for c in missing]))
    for c, (k, _, _) in zip(ids, left):
        for n, v in k.items():
            index.setdefault((n, v), []).append(c)
    for cid, (k, x, y) in zip(missing, right):
        hit = {n: index.get((n, v), []) if v else [] for n, v in k.items()}; row = {"cid": cid, "query": dav[cid], "proposed_by": {n: len(v) for n, v in hit.items()}, "entries": []}
        x, y = [mc.tanimoto(x, f) for _, f, _ in left], [mc.tanimoto(y, f) for _, _, f in left]
        for c in dict.fromkeys(e for v in hit.values() for e in v):
            i = ids.index(c); row["entries"].append({"cid": c, "structure": bdb[c], "keys": [n for n in hit if c in hit[n]], "similarity": round(x[i], 3), "rank": sum(z > x[i] for z in x) + 1,
                                                     "skeleton_similarity": round(y[i], 3), "skeleton_rank": sum(z > y[i] for z in y) + 1})
        rows.append(row)
    sizes = {n: sorted((len(v) for (m, k), v in index.items() if m == n and k), reverse=True) for n in ("connectivity", "tautomer", "skeleton")}
    a.out.write_text(json.dumps({"status": "descriptive, asked for in review", "collection": len(ids), "davis": len(dav), "values_shared_by_several_entries": {n: sum(x > 1 for x in v) for n, v in sizes.items()},
                                 "largest_group": {n: v[0] for n, v in sizes.items()}, "rows": rows}, indent=1))
    for r in rows:
        print(r["cid"], r["query"], r["proposed_by"], *(("\n     ", e) for e in r["entries"]))
    print({n: v[:3] for n, v in sizes.items()}, {n: sum(x > 1 for x in v) for n, v in sizes.items()})


if __name__ == "__main__":
    main()
