#!/usr/bin/env python3
"""The AHR-Join rows of Table 2 with the released preset, which confirms loose keys before calibration. Descriptive, asked for in review.

    python run_released_preset.py --data BindingDB_Kd.csv --output released_preset.json
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_key_baselines import score  # noqa: E402  (also sets the import path)


def run(job):
    data, seed, tautomer = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import run_c1_confirm as c1
    from run_v2_mixed_benchmark import build_mixed
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.presets import residual_contract
    left, right, _ = build_mixed(c1.load_rows(data, "A", seed), seed, .12)
    res = AHRJoinEngine(residual_contract(random_seed=seed, tautomer_key=tautomer)).join(left, right, oracle=lambda a, b: a.truth_key == b.truth_key)
    t = res.trace
    return "tautomer" if tautomer else "standard", seed, score(res.mapping(), left, right) | dict(calls=t.calibration_oracle_calls + t.execution_oracle_calls, status=t.certificate_status, limit=t.selected_verify_limit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    old = json.loads((HERE.parents[2] / "results/key_baselines/result.json").read_text()); out = {"status": "descriptive, asked for in review", "runs": {}}
    with ProcessPoolExecutor(6) as ex:
        for k, s, r in ex.map(run, [(str(a.data), s, t) for t in (False, True) for s in old["seeds"]]):
            out["runs"].setdefault(k, {})[s] = r | {"table5_calls": old["methods"][f"ahr_{k}"][str(s)]["calls"], "table5_recall": old["methods"][f"ahr_{k}"][str(s)]["recall"]}
    a.output.write_text(json.dumps(out, indent=1))
    for k, v in out["runs"].items():
        print(k, *(sum(x[f] for x in v.values()) / len(v) for f in ("calls", "table5_calls", "recall", "table5_recall")))
