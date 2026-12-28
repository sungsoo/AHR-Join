#!/usr/bin/env python3
"""Splits the residual that the tautomer key leaves into decidable and undecidable queries.

Requested in review after r_confirm: descriptive, no hypothesis, seeds, rule and definition of r_confirm.
On A and B the key leaves fewer than 100 partners, so no sample can be drawn and only the counts are reported.

    python run_tautomer_split.py --data DIR --output tautomer_split.json
"""
from __future__ import annotations

import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r_confirm/code"))
import run_r_confirm as rc  # noqa: E402

SEEDS = range(701, 709)


def job(x):
    *x, parts = x; done = Path(parts) / f"{x[2]}_{x[1]}.json"
    if done.exists():
        return json.loads(done.read_text())
    base = rc.c1.make_contract
    rc.c1.make_contract = lambda *a, **k: replace(base(*a, **k), tautomer_tier="verify_collisions")
    load, report = rc.c1.load_rows, rc.report
    if x[2] != "all":
        rc.report = lambda w, dec, *_: {"facts": rc.facts(w, dec)}
    try:
        out = rc.chemistry(x); done.write_text(json.dumps(out)); return out
    finally:
        rc.c1.make_contract, rc.c1.load_rows, rc.report = base, load, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8); a = ap.parse_args()
    import pandas as pd
    parts = a.output.with_suffix(""); parts.mkdir(exist_ok=True)
    t0, src, keys = time.time(), str(a.data / "BindingDB_Kd.csv"), {}
    u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
    with ProcessPoolExecutor(a.jobs) as ex:
        for part in ex.map(rc.rw.key_chunk, [u[i::200] for i in range(200)]):
            keys |= part
    with ProcessPoolExecutor(a.jobs, initializer=rc.rw.share_keys, initargs=(keys,)) as ex:
        rows = list(ex.map(job, [(src, s, w, rc.REPS, str(parts)) for w in ("A", "B", "all") for s in SEEDS]))
    a.output.write_text(json.dumps({"status": "descriptive, requested in review", "per_seed": rows, "seconds": round(time.time() - t0)}, indent=1))
    print("saved", a.output, round(time.time() - t0), "s")
