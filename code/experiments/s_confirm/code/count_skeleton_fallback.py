#!/usr/bin/env python3
"""How many structures keep the ordinary fingerprint because RDKit cannot parse their skeleton graph (Supplement S4).
python count_skeleton_fallback.py --data BindingDB_Kd.csv --output skeleton_fallback.json"""
import argparse, json
from pathlib import Path

from rdkit import Chem, RDLogger
from run_s_confirm import skeleton
from run_bindingdb_ahr_join import load_benchmark

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--data", required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    RDLogger.DisableLog("rdApp.*"); t = load_benchmark(Path(a.data), top_targets=10**6, per_target=10**6, seed=1201)
    n = t.groupby("Drug").size(); k = {s: skeleton(s) for s in n.index}
    bad = [s for s, v in k.items() if v is None or Chem.MolFromSmiles(v[1]) is None]
    out = {"structures": len(k), "fallback": len(bad), "no_key": sum(v is None for v in k.values()), "records": int(n[bad].sum()), "quaternary_nitrogen": sum(Chem.MolFromSmiles(s).HasSubstructMatch(Chem.MolFromSmarts("[NX4+;H0,n+]")) for s in bad), "smiles": sorted(bad)[:20]}
    a.output.write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "smiles"}, out["smiles"][:6])
