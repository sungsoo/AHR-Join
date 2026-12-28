#!/usr/bin/env python3
"""관문 G2. 같은 표본과 같은 계수를 넣었을 때 SUPG 공개 코드와 고른 임계값이 같은지 기존 5시드에서 확인한다.

같은 함수를 공개 코드의 관례(동점과 음수 하한의 처리)로 부른 same이 관문이다. 판정에 쓰는 원문 식의 관례로 부른
결과가 같은 점수에서 잘렸는지(formula_same_threshold)와 공개 코드가 모두 고른 횟수도 함께 적는다. 두 관례의 차이는 supg_count의 설명에 있다.
공개 코드(stanford-futuredata/supg, 커밋 cff4e7eb, Apache-2.0)는 고치지 않고 불러온다. 표본만 우리가 뽑은 것을 넣는다.
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_b_confirm as rn  # noqa: E402
from b_policies import COEF, supg_count, supg_sample  # noqa: E402


def official_count(a, lab, S, target, delta):
    """공개 코드의 RecallSelector가 고른 앞쪽 쌍의 수. 반환 집합에서 표본으로 더한 것은 뺀다."""
    from supg.sampler import ImportanceSampler
    from supg.selector import ApproxQuery, RecallSelector

    class Fixed(ImportanceSampler):
        def sample(self, max_idx, s):
            return S

    class Data:
        def get_ordered_idxs(self): return np.arange(len(a))
        def get_y_prob(self): return a
        def lookup(self, i): return lab[i].astype(int)
        def filter(self, i): return np.zeros(0, int)  # 표본의 짝을 더하지 않아야 임계값의 위치가 보인다

    q = ApproxQuery("rt", min_recall=target, delta=delta, budget=len(S))
    return len(RecallSelector(q, Data(), Fixed()).select())


def check(job):
    data, wl, seed, reps, src = job
    rn.quiet()
    sys.path.insert(0, src)
    sys.modules.setdefault("feather", types.ModuleType("feather"))  # 파일 읽기에만 쓰여 설치하지 않음
    p = rn.build(data, wl, seed); w = p.w
    draws, rng = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 9])
    out = {}
    for _ in range(reps):
        cal = int(w.scan[w.draw(draws, rn.N_CAL)].sum())
        for name, (a, lab, _) in p.scopes.items():
            o = p.order[name]; x, y = a[o], lab[o]
            S, m = supg_sample(x, cal, rng)
            mine = supg_count(x, y[S], S, m, COEF["official"], rn.TARGET, public=True)
            formula = supg_count(x, y[S], S, m, COEF["official"], rn.TARGET)
            pub = official_count(x, y, S, rn.TARGET, .05)
            r = out.setdefault(name, dict(n=0, same=0, public_selects_all=0, formula_same_threshold=0))
            r["n"] += 1; r["same"] += mine == pub; r["public_selects_all"] += pub == len(x)
            r["formula_same_threshold"] += bool(x[formula - 1] == x[pub - 1])
    return dict(workload=wl, seed=seed, scopes=out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True); ap.add_argument("--supg", required=True)
    ap.add_argument("--reps", type=int, default=100); ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    with ProcessPoolExecutor(10) as ex:
        rows = list(ex.map(check, [(a.data, k, s, a.reps, a.supg) for k in "AB" for s in rn.c1.PILOT_SEEDS]))
    ok = all(v["n"] == v["same"] for r in rows for v in r["scopes"].values())
    if a.output:
        a.output.write_text(json.dumps({"code_sha256": rn.code_hash(), "all_match": ok, "rows": rows}, indent=1))
    for r in rows:
        print(json.dumps(r))
    print("G2", ok)


if __name__ == "__main__":
    main()
