#!/usr/bin/env python3
"""Description only: repeats the policies of experiment 14 with the exact upper limit for inverse sampling, the .975 quantile of Beta(n, M - n) instead of Beta(n, M - n + 1), same seeds, and counts the unsafe combinations.

    python check_quantile.py --profiles PROFILES --reference policies.json --output FILE
"""
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import run_y_confirm as y  # noqa: E402


class Exact:
    ppf = staticmethod(lambda p, a, b: y.scipy_beta.ppf(p, a, b - 1))


def block(job):
    y.scipy_beta, y.beta = getattr(y, "scipy_beta", y.beta), Exact; return y.policies(job)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", type=Path, required=True); ap.add_argument("--reference", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); p = dict(np.load(a.profiles))
    ref = json.loads(a.reference.read_text())["rows"]; part = lambda c, k: {n: z for n, z in p.items() if n.startswith(f"{c}|{k}|")}
    jobs = [(part(z["workload"], z["key"]), z["workload"], z["key"], z["score"], i) for i, z in enumerate(ref)]
    with ProcessPoolExecutor(4) as ex:
        new = list(ex.map(block, jobs))
    pairs = [(a["policies"], b["policies"]) for a, b in zip(ref, new) if a["status"] == "sampled"]; out = {g: {"unsafe": sum(x[g]["low"] > .05 for x, _ in pairs), "unsafe_exact": sum(z[g]["low"] > .05 for _, z in pairs), "largest_change": max(abs(x[g]["low"] - z[g]["low"]) for x, z in pairs)} for g in pairs[0][0]}
    a.output.write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
