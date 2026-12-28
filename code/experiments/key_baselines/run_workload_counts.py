#!/usr/bin/env python3
"""Counts of the chemistry workloads that Supplement S4 states.   python run_workload_counts.py --data BindingDB_Kd.csv --output workload_counts.json"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import run_key_baselines  # noqa: E402,F401  (sets the import path)
import run_c1_confirm as c1  # noqa: E402
from run_bindingdb_ahr_join import load_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--data", required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    import pandas as pd
    t = pd.read_csv(a.data); ok = t[t["Target_ID"].notna()] if "Target_ID" in t else t.dropna(subset=[c for c in t.columns if "Target" in c and "ID" in c])
    tid = "Target_ID" if "Target_ID" in t else next(c for c in t.columns if "Target" in c and "ID" in c); sizes = ok.drop_duplicates(["Drug_ID", tid]).groupby(tid).size().sort_values(ascending=False, kind="stable")
    out = {"rows": len(t), "without_target": len(t) - len(ok), "pairs_by_identifier": int(len(ok.drop_duplicates(["Drug_ID", tid]))), "pairs_by_string": int(len(ok.drop_duplicates(["Drug", tid]))), "targets": int(ok[tid].nunique()),
           "structures": int(load_benchmark(Path(a.data), top_targets=10**6, per_target=10**6, seed=701)["Drug"].nunique()), "A_records_of_targets": int(sizes[:20].sum()), "B_records_of_targets": int(sizes[20:60].sum())}
    for w in "AB":
        x, y = ({(r["Drug_ID"], r[tid]) for r in c1.load_rows(a.data, w, s).to_dict("records")} for s in (701, 702)); out |= {f"{w}_drawn": len(x), f"{w}_shared_701_702": len(x & y)}
    a.output.write_text(json.dumps(out, indent=1)); print(out)


if __name__ == "__main__":
    main()
