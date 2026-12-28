#!/usr/bin/env python3
"""Bias of n/M, the share of residual queries in U that the engine prints, under the released rule for n (Section 3.2).   python check_share.py --output share.json"""
import argparse, json, math
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args(); g = np.random.default_rng(20261227); out = []
    for w, u in ((800, 700), (1132, 344), (2000, 1000), (5000, 4600), (20000, 5000), (28000, 17000), (62274, 3239), (40000, 1200)):
        x = np.zeros(w, bool); x[:u] = True; est, fixed = [], []
        for _ in range(4000):
            g.shuffle(x); at = np.flatnonzero(x) + 1; m = at[99]; n = max(100, math.ceil(99 * w / (m - 1) / 40)); n = min(n, u)
            est.append(n / at[n - 1]); fixed.append(100 / m)
        out.append({"residual": w, "partners": u, "relative_bias": float(np.mean(est) * w / u - 1), "standard_error": float(np.std(est) * w / u / math.sqrt(len(est))), "relative_bias_n100": float(np.mean(fixed) * w / u - 1)}); print(out[-1])
    a.output.write_text(json.dumps(out, indent=1))
