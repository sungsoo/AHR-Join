#!/usr/bin/env python3
"""REQ-10 확인 실험 실행기. 기준은 ../plan.toml(잠금), 점수 계산은 ../../c1_confirm/code의 것을 그대로 쓴다.

  --mode check    기존 5시드에서 엔진과 대조하고(관문 G5) 결과를 --output에 저장한다. 재현율은 출력하지 않는다.
  --mode confirm  새 시드를 실행한다. 잠금, 데이터, 엔진 대조 가운데 하나라도 맞지 않으면 거부한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]  # INS-v1/code
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "c1_confirm" / "code"), str(CODE / "src"), str(CODE / "experiments")]
import run_c1_confirm as c1  # noqa: E402
from confirm_policies import FINE, FLOOR, select_cp, slack_target  # noqa: E402
from k_policies import LADDER, T0, in_top, select_k_bargain, select_k_cp, select_t_topk  # noqa: E402

TARGET, N_CAL, CURVE, REPS, K_NOW = 0.95, 100, (60, 100, 150, 200), 200, 3
NAMES = {"A": "A_top20", "B": "B_rank21_60"}


class KWorkload(c1.Workload):
    """확인 한도 K를 임계값과 함께 바꿀 수 있는 작업부하. 연결 키 확인은 모든 방법에서 같다."""

    def __init__(self, p):
        super().__init__(p)
        self.tr = np.nan_to_num(self.truth, nan=-1.0)
        self._cnt, self._k = {}, {}

    def at_k(self, t, k):
        if t not in self._cnt:
            self._cnt[t] = np.array([int((s >= t).sum()) for s in self.scores])
        if (t, k) not in self._k:
            cnt = self._cnt[t] if k == 0 else np.minimum(k, self._cnt[t])
            hit = self.has & (self.tr >= t) & in_top(self.rank, k)
            self._k[t, k] = (hit, self.conn + np.where(hit, self.rank + 1, cnt))
        return self._k[t, k]

    def measure_k(self, t, k, drawn):
        hit, calls = self.at_k(t, k)
        rest = np.ones(self.n_res, bool); rest[drawn] = False
        held = self.has & rest
        cal, exe = int(self.scan[drawn].sum()), int(calls[rest].sum()) + self.ex_calls
        accepted = self.n_exact + int(hit.sum())
        return dict(threshold=t, verify_limit=k, final_residual_recall=hit[self.has].mean(),
                    survival=(self.tr >= t)[self.has].mean(),
                    heldout_final_residual_recall=hit[held].mean() if held.any() else np.nan,
                    overall_final_recall=(self.ex_ok + hit.sum()) / (self.ex_pos + self.pos),
                    precision=(self.ex_ok + hit.sum()) / accepted,
                    calibration_calls=cal, execution_calls=exe, total_calls=cal + exe,
                    cost_ratio=(cal + exe) / self.full_calls)


def summarize(rows):
    ok = [r for r in rows if r is not None]
    out = {"certified_rate": len(ok) / len(rows),
           "certified_final_below": sum(r["final_residual_recall"] < TARGET for r in ok) / len(rows),
           "certified_overall_below": sum(r["overall_final_recall"] < TARGET for r in ok) / len(rows),
           "limits": {str(k): v for k, v in sorted(Counter(r["verify_limit"] for r in ok).items())}}
    for key in (ok[0] if ok else ()):
        if key != "verify_limit":
            v = np.array([r[key] for r in ok], float)
            out[key] = float(np.nanmean(v)) if not np.isnan(v).all() else None
    return out


def paired(a, b):
    """둘 다 인증한 반복에서만 최종 잔여 재현율의 차이와 총 호출의 증가율(a 기준)을 구한다."""
    z = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    mean = lambda v: float(np.mean(v)) if v else None
    return {"both_certified": len(z) / len(a),
            "diff": mean([x["final_residual_recall"] - y["final_residual_recall"] for x, y in z]),
            "cost_increase": mean([x["total_calls"] / y["total_calls"] - 1 for x, y in z])}


def methods(w, eval_w, rng, n, reps, extra):
    goal = slack_target(eval_w.n_exact, eval_w.n_res)
    rows, same = {}, 0

    def add(name, t, k, used):
        rows.setdefault(name, []).append(None if t is None or k is None else eval_w.measure_k(t, k, used))

    for _ in range(reps):
        d = w.draw(rng, n)
        m = d[w.has[d]]
        s, r = w.truth[m], w.rank[m]
        used = d if eval_w is w else np.array([], int)
        ts = select_cp(s, FINE, TARGET)
        add("e2e_select", T0, select_k_cp(s, r, TARGET), used)
        add("survival_k3", ts, K_NOW, used)
        add("slack_e2e", T0, select_k_cp(s, r, goal), used)
        if extra:
            add("bargain_e2e", T0, select_k_bargain(s, r, TARGET), used)
            for k in LADDER:
                tk = select_t_topk(s, r, k, TARGET)
                add(f"e2e_fixed/{k}", tk, k, used)
                add(f"survival_fixed/{k}", ts, k, used)
                same += k == 0 and tk == ts
    out = {k: summarize(v) for k, v in rows.items()}
    out["_pairs"] = {k: paired(rows["e2e_select"], v) for k, v in rows.items() if k != "e2e_select"}
    out["_slack_goal"] = goal
    if extra:
        out["_same_threshold_no_limit"] = same / reps
    return out


def run_seed(job):
    data, seed, reps = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    W = {k: KWorkload(c1.profile(data, k, seed)[0]) for k in "AB"}
    out = {"seed": seed, "sizes": {}, "main": {}, "curve": {}}
    for k, w in W.items():
        n = NAMES[k]
        out["sizes"][n] = dict(exact=w.n_exact, residual=w.n_res, residual_true=int(w.has.sum()),
                               below_floor=w.pos - int(w.has.sum()), full_calls=w.full_calls)
        out["main"][n] = methods(w, w, np.random.default_rng([seed, 1]), N_CAL, reps, True)
        for m in CURVE:
            out["curve"][f"{n}/{m}"] = methods(w, w, np.random.default_rng([seed, 2, m]), m, reps, False)
    out["shift"] = {"A_to_B": methods(W["A"], W["B"], np.random.default_rng([seed, 3]), N_CAL, reps, False)}
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------- 엔진 대조(G5)
def engine_check(job):
    data, workload, seed = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.models import JoinContract
    p, left, right = c1.profile(data, workload, seed)
    w = KWorkload(p)
    d = w.draw(np.random.default_rng([seed, 1]), N_CAL)
    m = d[w.has[d]]; s, r = w.truth[m], w.rank[m]
    keys = {p["keys"][w.res[i]] for i in d}
    cal = [x for x in right if x.key in keys]; exe = [x for x in right if x.key not in keys]
    lt = {l.key: l.truth_key for l in left}; rt = {x.key: x.truth_key for x in right}
    rest = np.ones(w.n_res, bool); rest[d] = False
    by_key = {p["keys"][w.res[i]]: i for i in d}
    order = list(cal); random.Random(seed).shuffle(order)
    engine_cal = n_true = 0
    for x in order:
        if n_true == N_CAL:
            break
        i = by_key[x.key]; engine_cal += int(w.scan[i]); n_true += bool(w.has[i])
    base = dict(target_recall=TARGET, confidence=.95, sample_size=N_CAL, thresholds=FINE, coverage_floor=FLOOR,
                uncertain_margin=.025, max_oracle_candidates=K_NOW, random_seed=seed,
                connectivity_tier="verify_collisions", verify_all_approximate=True)
    if "on_unmet" in JoinContract.__dataclass_fields__:
        base["on_unmet"] = "flag"      # this comparison counts the output of refused runs; newer engines withhold it
    k_sel, ts = select_k_cp(s, r, TARGET), select_cp(s, FINE, TARGET)
    cases = {"ladder": (dict(calibration_success="topk", verify_limit_ladder=LADDER), T0, k_sel, LADDER[0]),
             "survival_k3": ({}, ts, K_NOW, K_NOW)}
    for k in (0, 3, 10):
        tk = select_t_topk(s, r, k, TARGET)
        cases[f"fixed_{k}"] = (dict(calibration_success="topk", approx_verify_limit=k), tk, k, k)
    bad = {}
    for name, (kw, t, k, k_refused) in cases.items():
        met = t is not None and k is not None
        t, k = (T0 if t is None else t), (k_refused if k is None else k)
        res = AHRJoinEngine(JoinContract(**base, **kw)).join(
            left, exe, oracle=lambda l, x: l.truth_key == x.truth_key, calibration_right=cal)
        tr = res.trace
        hit, calls = w.at_k(t, k)
        mine = dict(met=met, threshold=t, limit=k, calibration=engine_cal,
                    execution=int(calls[rest].sum()) + w.ex_calls, correct=w.ex_ok + int(hit[rest].sum()))
        eng = dict(met=tr.contract_met, threshold=tr.selected_threshold, limit=tr.selected_verify_limit,
                   calibration=tr.calibration_oracle_calls, execution=tr.execution_oracle_calls,
                   correct=sum(lt[l] == rt[x] for x, l in res.mapping().items()))
        diff = [q for q in mine if mine[q] != eng[q]]
        if diff:
            bad[name] = diff  # 값은 남기지 않는다(기존 시드의 방법별 결과를 보지 않기 위함)
    return dict(workload=workload, seed=seed, cases=len(cases), match=not bad, differs=bad)


# ---------------------------------------------------------------- 실행
def code_hash():
    files = sorted([*HERE.glob("*.py"), *(HERE.parents[1] / "c1_confirm" / "code").glob("*.py"),
                    *(CODE / "src/txagentrag/join").glob("*.py"), CODE / "experiments/run_v2_mixed_benchmark.py",
                    CODE / "experiments/run_bindingdb_ahr_join.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def verify_lock():
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
    lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
    h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if h != lock["sha256"]:
        sys.exit("plan.toml이 잠금과 다릅니다.")
    return plan, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("check", "confirm"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--check-file", type=Path, help="confirm에서 필요한 엔진 대조 결과")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if hashlib.sha256(a.data.read_bytes()).hexdigest() != c1.DATA_SHA:
        sys.exit("데이터 해시가 계획서와 다릅니다.")
    if a.output.exists():
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오(이전 결과를 덮어쓰지 않음).")
    plan, h = verify_lock()
    if a.mode == "check":
        jobs = [(str(a.data), k, s) for k in "AB" for s in c1.PILOT_SEEDS]
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            rows = list(ex.map(engine_check, jobs))
        ok = all(r["match"] for r in rows)
        out = {"plan_sha256": h, "code_sha256": code_hash(), "all_match": ok, "rows": rows}
    else:
        chk = json.loads(a.check_file.read_text(encoding="utf-8")) if a.check_file else {}
        if not chk.get("all_match") or chk.get("code_sha256") != code_hash() or chk.get("plan_sha256") != h:
            sys.exit("G5: 지금 코드와 계획으로 통과한 엔진 대조 결과가 필요합니다(--mode check).")
        ok = True
        with ProcessPoolExecutor(a.jobs) as ex:
            per = list(ex.map(run_seed, [(str(a.data), s, REPS) for s in plan["seeds"]["values"]]))
        out = {"plan_sha256": h, "code_sha256": code_hash(), "data_sha256": c1.DATA_SHA, "reps": REPS,
               "engine_check": chk, "per_seed": per}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.mode == "check":
        for r in out["rows"]:
            print(json.dumps(r, ensure_ascii=False))
    print(f"저장: {a.output}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
