#!/usr/bin/env python3
"""Complete engine runs with the skeleton similarity and with the skeleton key, compared with the runner of the experiments.

    python check_engine_skeleton.py --data DIR --output skeleton_engine_check.json      (workload A, two seeds; about ten seconds)
With the skeleton key fewer than 100 residual partners remain; then only calls and correct links can be compared.
"""
import argparse, functools, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import run_s_confirm as s

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "r_confirm/code"))
import check_engine as c  # noqa: E402

released = c.residual_contract


def job(x):
    data, similarity, key, seed = x
    with s.setting(similarity, key):
        c.residual_contract = functools.partial(released, tautomer_key=key != "standard")
        try:
            r = {"similarity": similarity, "key": key} | c.job((data, "A", seed, 0, 40, "partners"))
        finally:
            c.residual_contract = released
    r["exhaustive"] = r["runner"]["n"] == 10**9      # fewer than 100 partners exist: every residual query is scanned and no test takes place
    if r["exhaustive"]:
        r["match"] = all(r["runner"][k] == r["engine"][k] for k in ("calls", "correct"))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    cases = [(a.data, m, k, seed) for m, k in (("morgan", "standard"), ("skeleton", "standard"), ("morgan", "skeleton")) for seed in (1201, 1202)]
    with ProcessPoolExecutor(6) as ex:
        out = list(ex.map(job, cases))
    a.output.write_text(json.dumps(c.source_hash(__file__, s.__file__, c.__file__) | {"all_match": all(r["match"] for r in out), "runs": out}, indent=1))
    for r in out:
        print(r["similarity"], r["key"], r["seed"], "agrees" if r["match"] else "DIFFERS", r["runner"], "" if r["match"] else r["engine"], r["seconds"])
