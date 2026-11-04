#!/usr/bin/env python3
"""v2: rebuild the BindingDB workloads on this machine and compare their SHA-256 with the package results.

    python tools/workload_digest.py --data <ws>/data/public/BindingDB_Kd.csv --results results

Every main-seed result file (results/raw/multiseed/binding_<seed>.json) records `workload_sha256`.
If this machine builds a different workload, every downstream number would differ, so stage 06 stops here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code" / "src"), str(ROOT / "code" / "experiments")]
from run_bindingdb_ahr_join import build_records, load_benchmark  # noqa: E402
from txagentrag.join.workload import records_sha256  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    bad = 0
    for f in sorted((a.results / "raw" / "multiseed").glob("binding_*.json")):
        d = json.loads(f.read_text()); seed = int(d["seed"])
        df = load_benchmark(a.data, top_targets=int(d.get("top_targets", 20)) if isinstance(d.get("top_targets"), int) else 20,
                            per_target=int(d.get("per_target_cap", 50)), seed=seed)
        left, right, _ = build_records(df, seed)
        got, want = records_sha256(left, right), d.get("workload_sha256")
        ok = got == want
        bad += not ok
        print(f"seed {seed}: {'OK' if ok else 'MISMATCH'} local={got[:16]} package={str(want)[:16]}")
    print("WORKLOAD DIGESTS MATCH" if bad == 0 else f"{bad} WORKLOAD DIGEST MISMATCH(ES)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
