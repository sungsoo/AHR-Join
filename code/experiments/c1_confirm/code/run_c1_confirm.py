#!/usr/bin/env python3
"""중심 주장 확인 실험 실행기(REQ-3의 ㄱ~ㄹ). 기준은 ../plan.toml, 설명은 ../PLAN_KO.md.

  --mode check    기존 시드로 엔진과 대조한다. 방법별 재현율은 출력하지 않는다.
  --mode confirm  잠근 계획의 새 시드를 실행한다. 잠금이 다르거나 REQ-7이 반영되지 않은 엔진이면 거부한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from confirm_policies import COARSE, FINE, FLOOR, select_bargain, select_cp, slack_target  # noqa: E402

DATA_SHA = "cab88dd05a2d0aec348fb83e0411d549f0526baa5d8f077454d270bc7448c924"
PILOT_SEEDS = (11, 17, 23, 31, 47)
K = 3          # 쿼리당 실행 확인 수
N_CAL = 100    # 주 보정 표본(대응이 있는 잔여 쿼리 수)
CURVE = (60, 100, 150, 200)
TARGET = 0.95
ROWS = {"A": 3545, "B": 2400}  # 계획서의 행 수. A는 표적마다 최대 200행, B는 최대 60행


def add_paths(code: Path):
    for p in (code / "src", code / "experiments"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


# ---------------------------------------------------------------- 점수 계산
def make_contract(seed, thresholds, sample_size=1):
    from dataclasses import fields
    from txagentrag.join.models import JoinContract
    kw = dict(target_recall=TARGET, confidence=.95, sample_size=sample_size, uncertain_margin=.025,
              max_oracle_candidates=K, use_qualifier_blocking=True, random_seed=seed,
              connectivity_tier="verify_collisions", verify_all_approximate=True)
    if "coverage_floor" in {f.name for f in fields(JoinContract)}:  # REQ-7 반영 엔진
        return JoinContract(thresholds=tuple(thresholds), coverage_floor=FLOOR, **kw)
    return JoinContract(thresholds=tuple(thresholds) + (FLOOR,), **kw)  # 이전 엔진: 바닥이 min(Theta)


def load_rows(data, workload, seed):
    from run_bindingdb_ahr_join import load_benchmark
    if workload == "A":
        df = load_benchmark(Path(data), top_targets=20, per_target=200, seed=seed)
    else:
        df = load_benchmark(Path(data), top_targets=60, per_target=60, seed=seed)
        keep = list(dict.fromkeys(df["Target_ID"]))[20:60]
        df = df[df["Target_ID"].isin(keep)].reset_index(drop=True)
    if len(df) != ROWS[workload]:
        raise ValueError(f"작업부하 {workload}의 행 수 {len(df)}가 계획서의 {ROWS[workload]}와 다름")
    return df


def profile(data, workload, seed):
    """모든 쿼리의 참 대응 점수와 oracle 호출 수. 확인용 정답은 측정과 oracle에만 쓴다."""
    from run_v2_mixed_benchmark import build_mixed
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.models import JoinTrace
    left, right, _ = build_mixed(load_rows(data, workload, seed), seed, .12)
    e = AHRJoinEngine(make_contract(seed, COARSE))
    lc, raw, can, ik, blocks = e._index(left)
    rc = {r.key: e.canonicalizer.canonicalize(r.representation) for r in right}
    have = {l.truth_key for l in left}
    tr = JoinTrace(total_queries=len(right))
    q = {k: [] for k in ("exact", "exact_ok", "positive", "truth", "rank", "scan_calls", "conn_calls")}
    score_rows = []
    for r in right:
        seen = {}

        def orc(l, rr):
            return seen.setdefault(l.key, l.truth_key == rr.truth_key)

        p = e._profile_query(r, rc, lc, blocks, orc, tr)
        pos = r.truth_key in have
        exact = p is None
        ok = False
        if exact:
            m = e._unique_exact_match(r, rc[r.key], raw, can, ik)
            ok = (m.truth_key == r.truth_key) if m is not None else any(seen.values())
        s = np.array([x for x in (p[1] if p else []) if x >= FLOOR])
        truth = p[0] if p and p[0] is not None else np.nan
        rank = -1
        if not np.isnan(truth):  # 동점은 엔진과 같은 순서(점수 내림차순, 키 오름차순)
            comp = sorted(((e.canonicalizer.tanimoto(lc[l.key], rc[r.key]), l) for l in e._block_candidates(r, blocks)),
                          key=lambda z: (-z[0], z[1].key))
            rank = next(i for i, (_, l) in enumerate(comp) if l.truth_key == r.truth_key)
        q["exact"].append(exact); q["exact_ok"].append(ok); q["positive"].append(pos)
        q["truth"].append(truth); q["rank"].append(rank); q["scan_calls"].append(len(seen))
        q["conn_calls"].append(0 if exact else min(K, len(e._connectivity_candidates(r, rc[r.key]))))
        score_rows.append(s)
    out = {k: np.array(v) for k, v in q.items()}
    out["scores"] = score_rows
    out["keys"] = [r.key for r in right]
    return out, left, right


# ---------------------------------------------------------------- 작업부하와 측정
class Workload:
    """정확 식별과 잔여로 나눈 쿼리 모음. 임계값마다의 생존과 비용을 미리 계산한다."""

    def __init__(self, p, exact_idx=None, res_idx=None):
        ex = np.flatnonzero(p["exact"]) if exact_idx is None else exact_idx
        rs = np.flatnonzero(~p["exact"]) if res_idx is None else res_idx
        self.res = rs
        self.n_exact, self.n_res = len(ex), len(rs)
        self.ex_ok = int(p["exact_ok"][ex].sum()); self.ex_pos = int(p["positive"][ex].sum())
        self.ex_calls = int(p["scan_calls"][ex].sum())
        self.truth, self.rank = p["truth"][rs], p["rank"][rs]
        self.scan, self.conn = p["scan_calls"][rs], p["conn_calls"][rs]
        self.has = ~np.isnan(self.truth)
        self.pos = int(p["positive"][rs].sum())  # 바닥 아래의 대응도 포함
        self.scores = [p["scores"][i] for i in rs]
        self.full_calls = self.ex_calls + int(self.scan.sum())
        self._c = {}

    def at(self, t):
        if t not in self._c:
            cnt = np.minimum(K, np.array([int((s >= t).sum()) for s in self.scores]))
            hit = self.has & (self.rank < cnt) & (np.nan_to_num(self.truth, nan=-1) >= t)
            surv = np.nan_to_num(self.truth, nan=-1) >= t
            self._c[t] = (surv, hit, self.conn + np.where(hit, self.rank + 1, cnt))
        return self._c[t]

    def draw(self, rng, n):
        """잔여를 무작위로 훑어 대응이 있는 쿼리 n개가 모일 때까지 뽑는다."""
        order = rng.permutation(self.n_res)
        c = np.cumsum(self.has[order])
        if c[-1] < n:
            raise ValueError(f"대응이 있는 잔여 쿼리가 {c[-1]}개로 {n}개보다 적음")
        return order[: int(np.searchsorted(c, n)) + 1]

    def measure(self, t, drawn):
        surv, hit, calls = self.at(t)
        rest = np.ones(self.n_res, bool); rest[drawn] = False
        cal, exe = int(self.scan[drawn].sum()), int(calls[rest].sum()) + self.ex_calls
        held = self.has & rest
        accepted = self.n_exact + int(hit.sum())
        return dict(threshold=t, residual_recall=surv[self.has].mean(),
                    overall_recall=(self.ex_ok + surv[self.has].sum()) / (self.ex_pos + self.pos),
                    heldout_residual_recall=surv[held].mean() if held.any() else np.nan,
                    final_recall=(self.ex_ok + hit.sum()) / (self.ex_pos + self.pos),
                    precision=(self.ex_ok + hit.sum()) / accepted if accepted else np.nan,
                    calibration_calls=cal, execution_calls=exe, cost_ratio=(cal + exe) / self.full_calls)


def summarize(rows):
    """반복 결과를 시드 하나의 관측치로 줄인다. 거부한 반복은 재현율 평균에서 빠진다."""
    ok = [r for r in rows if r is not None]
    out = {"certified_rate": len(ok) / len(rows),
           "certified_residual_below": sum(r["residual_recall"] < TARGET for r in ok) / len(rows),
           "certified_overall_below": sum(r["overall_recall"] < TARGET for r in ok) / len(rows)}
    for k in (ok[0] if ok else ()):
        v = np.array([r[k] for r in ok], float)
        out[k] = float(np.nanmean(v)) if not np.isnan(v).all() else None
    return out


def paired(a, b):
    d = [x["residual_recall"] - y["residual_recall"] for x, y in zip(a, b) if x is not None and y is not None]
    return {"both_certified": len(d) / len(a), "diff": float(np.mean(d)) if d else None}


def main_methods(w, eval_w, rng, n, grid, reps, extra):
    """같은 표본을 모든 방법이 나누어 쓴다. eval_w가 다르면 이동 조건이다."""
    rows = {k: [] for k in ("ahr_residual", "slack_bas") + (("bargain_residual", "bargain_residual_official",
            "bargain_all", "slack_true_count") if extra else ())}
    goal = slack_target(eval_w.n_exact, eval_w.n_res)
    goal_true = slack_target(eval_w.n_exact, int(eval_w.has.sum()))  # 참 대응 수를 안다고 본 여유의 최대치
    same_t = 0
    for _ in range(reps):
        d = w.draw(rng, n)
        s = w.truth[d][w.has[d]]
        t = {"ahr_residual": select_cp(s, grid, TARGET), "slack_bas": select_cp(s, grid, goal)}
        same_t += t["ahr_residual"] == t["slack_bas"]
        if extra:
            t["bargain_residual"] = select_bargain(s, grid, TARGET)
            t["bargain_residual_official"] = select_bargain(s, grid, TARGET, variant="official")
            t["slack_true_count"] = select_cp(s, grid, goal_true)
            # 전체 범위: 같은 잔여 표본에, 무작위로 섞였을 때 함께 뽑혔을 정확 식별을 끼워 넣는다
            tot = int(w.has.sum())
            seq = np.zeros(w.n_exact + tot, bool)
            seq[rng.choice(len(seq), tot, replace=False)] = True
            cut = int(np.flatnonzero(seq)[n - 1]) + 1
            mix = np.ones(cut); mix[seq[:cut]] = s
            t["bargain_all"] = select_bargain(mix, grid, TARGET)
        used = d if eval_w is w else np.array([], int)
        for k, v in t.items():
            rows[k].append(None if v is None else eval_w.measure(v, used))
    out = {k: summarize(v) for k, v in rows.items()}
    out["_pairs"] = {k: paired(rows["ahr_residual"], v) for k, v in rows.items() if k != "ahr_residual"}
    out["_same_threshold_rate"] = same_t / reps
    out["_slack_goal"] = goal
    return out


def factorial(w, rng, reps, n_srs=200):
    """ㄱ. 대응이 있는 쿼리의 단순 무작위 표본을 네 조합이 함께 쓴다(보조 격자)."""
    names = {("all", "bonferroni"): "all_bonferroni", ("all", "fixed_sequence"): "all_fixed",
             ("res", "bonferroni"): "res_bonferroni", ("res", "fixed_sequence"): "res_fixed"}
    rows = {v: [] for v in names.values()}
    has = np.flatnonzero(w.has); tot = w.n_exact + len(has)
    for _ in range(reps):
        pick = rng.choice(tot, n_srs, replace=False)
        d = has[pick[pick >= w.n_exact] - w.n_exact]
        ne = int((pick < w.n_exact).sum())
        for (scope, proc), name in names.items():
            t = select_cp(w.truth[d], COARSE, TARGET, procedure=proc, exact=ne if scope == "all" else 0)
            rows[name].append(None if t is None else w.measure(t, d))
    return {k: summarize(v) for k, v in rows.items()}


def pi_workloads(p, rng):
    """ㄷ. 잔여 430개(대응 있음 250, 없음 180)를 고정하고 정확 식별 수만 바꾼다."""
    res = np.flatnonzero(~p["exact"])
    yes = res[~np.isnan(p["truth"][res])]
    no = res[~p["positive"][res]]
    fixed = np.concatenate([rng.choice(yes, 250, replace=False), rng.choice(no, 180, replace=False)])
    ex = rng.permutation(np.flatnonzero(p["exact"]))
    return {f"A_pi{lab}": Workload(p, ex[:n], fixed) for lab, n in (("00", 0), ("50", 250), ("80", 1000), ("90", 2250))}


def run_seed(job):
    code, data, seed, reps = job
    add_paths(Path(code))
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    pa, pb = (profile(data, k, seed)[0] for k in "AB")
    prof_s = time.time() - t0
    A, B = Workload(pa), Workload(pb)
    pi = pi_workloads(pa, np.random.default_rng([seed, 9]))
    out = {"seed": seed, "sizes": {}, "main": {}, "curve": {}, "shift": {}}
    for name, w in [("A_top20", A), ("B_rank21_60", B), *pi.items()]:
        out["sizes"][name] = dict(exact=w.n_exact, residual=w.n_res, residual_true=int(w.has.sum()),
                                  below_floor=w.pos - int(w.has.sum()), full_calls=w.full_calls,
                                  outside_guarantee=1 - int(w.has.sum()) / w.n_res)
        for gi, (g, grid) in enumerate((("fine", FINE), ("coarse", COARSE))):
            # 두 격자는 같은 난수로 같은 표본을 쓴다
            out["main"][f"{name}/{g}"] = main_methods(w, w, np.random.default_rng([seed, 1]), N_CAL, grid, reps, True)
    for name, w in (("A_top20", A), ("B_rank21_60", B)):
        for n in CURVE:
            out["curve"][f"{name}/{n}"] = main_methods(w, w, np.random.default_rng([seed, 2, n]), n, FINE, reps, False)
    for g, grid in (("fine", FINE), ("coarse", COARSE)):
        out["shift"][f"A_to_B/{g}"] = main_methods(A, B, np.random.default_rng([seed, 3]), N_CAL, grid, reps, False)
    out["factorial"] = factorial(pi["A_pi50"], np.random.default_rng([seed, 4]), reps)
    out["seconds"] = {"profile": round(prof_s, 1), "total": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------- 엔진 대조
def engine_check(job):
    """같은 표본을 실제 엔진에 넣어 임계값, 호출 수, 맞힌 수가 이 실행기의 계산과 같은지 본다."""
    code, data, workload, seed = job
    add_paths(Path(code))
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from txagentrag.join.engine import AHRJoinEngine
    p, left, right = profile(data, workload, seed)
    w = Workload(p)
    d = w.draw(np.random.default_rng([seed, 1]), N_CAL)
    contract = make_contract(seed, COARSE, N_CAL)
    s = w.truth[d][w.has[d]]
    t = select_cp(s, contract.thresholds, TARGET)
    keys = {p["keys"][w.res[i]] for i in d}
    cal = [r for r in right if r.key in keys]; exe = [r for r in right if r.key not in keys]
    res = AHRJoinEngine(contract).join(left, exe, oracle=lambda l, r: l.truth_key == r.truth_key, calibration_right=cal)
    tr = res.trace
    lt = {l.key: l.truth_key for l in left}; rt = {r.key: r.truth_key for r in right}
    got = sum(lt[l] == rt[r] for r, l in res.mapping().items())
    use = t if t is not None else contract.thresholds[-1]
    _, hit, calls = w.at(use)
    rest = np.ones(w.n_res, bool); rest[d] = False
    # 엔진은 받은 보정 표본을 다시 섞고 대응이 있는 쿼리 N_CAL개가 차면 멈춘다. 같은 순서로 세어 대조한다.
    by_key = {p["keys"][w.res[i]]: i for i in d}
    order = list(cal); random.Random(seed).shuffle(order)
    engine_cal = n_true = 0
    for r in order:
        if n_true == N_CAL:
            break
        i = by_key[r.key]; engine_cal += int(w.scan[i]); n_true += bool(w.has[i])
    mine = dict(met=t is not None, threshold=use, calibration=engine_cal,
                execution=int(calls[rest].sum()) + w.ex_calls, correct=w.ex_ok + int(hit[rest].sum()))
    eng = dict(met=tr.contract_met, threshold=tr.selected_threshold, calibration=tr.calibration_oracle_calls,
               execution=tr.execution_oracle_calls, correct=got)
    bad = [k for k in mine if mine[k] != eng[k]]
    return dict(workload=workload, seed=seed, match=not bad,
                differs={k: (mine[k], eng[k]) for k in bad if k not in ("correct",)} | ({"correct": "다름"} if "correct" in bad else {}))


# ---------------------------------------------------------------- 실행
def verify_lock():
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
    lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
    h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if h != lock["sha256"]:
        sys.exit("plan.toml이 잠금과 다릅니다. relock --reason으로 이력을 남긴 뒤 실행하십시오.")
    return plan, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("check", "confirm"), required=True)
    ap.add_argument("--code", type=Path, required=True, help="엔진이 있는 code 폴더")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if hashlib.sha256(a.data.read_bytes()).hexdigest() != DATA_SHA:
        sys.exit("데이터 해시가 계획서와 다릅니다.")
    add_paths(a.code)
    if a.mode == "check":
        jobs = [(str(a.code), str(a.data), k, s) for k in "AB" for s in PILOT_SEEDS]
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            rows = list(ex.map(engine_check, jobs))
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
        sys.exit(0 if all(r["match"] for r in rows) else 1)
    plan, h = verify_lock()
    from dataclasses import fields
    from txagentrag.join.models import JoinContract
    if "coverage_floor" not in {f.name for f in fields(JoinContract)}:
        sys.exit("REQ-7(점수 바닥 분리)이 반영되지 않은 엔진입니다. 새 판 폴더의 code를 지정하십시오.")
    if a.output is None or a.output.exists():
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오(이전 결과를 덮어쓰지 않음).")
    if a.reps != 200:
        sys.exit("계획서의 반복 수는 200입니다.")
    with ProcessPoolExecutor(a.jobs) as ex:
        per = list(ex.map(run_seed, [(str(a.code), str(a.data), s, a.reps) for s in plan["seeds"]["values"]]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"plan_sha256": h, "data_sha256": DATA_SHA, "reps": a.reps, "per_seed": per},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {a.output}")


if __name__ == "__main__":
    main()
