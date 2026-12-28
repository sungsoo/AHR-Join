#!/usr/bin/env python3
"""REQ-3 남은 비교(SUPG, Splink, Dedupe)의 실행기. 기준은 ../plan.toml(잠금), 설명은 ../PLAN_KO.md.

  --mode reproduce  관문 G1. 채택한 REQ-10 결과의 시드 201~205를 이 실행기의 경로로 다시 구해 대조한다.
  --mode dry        기존 5시드에서 시간과 오류만 확인한다. 방법별 결과는 출력하지도 저장하지도 않는다.
                    --tool-python과 --output을 주면 관문 G4의 기록을 남긴다.
  --mode gates      G1(reproduce), G2(gate_supg.py), G4(dry)의 기록을 하나로 모은다.
  --mode confirm    새 시드. 잠금, 데이터, 관문 기록 가운데 하나라도 맞지 않으면 거부한다.

도구는 별도 가상환경의 tool_scores.py가 실행한다. 넘기는 파일에는 학습 쌍의 라벨만 있고 나머지 정답은 없다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]  # INS-v1/code
K_CODE = HERE.parents[1] / "k_confirm" / "code"
sys.path[:0] = [str(HERE), str(K_CODE)]
import run_k_confirm as rk  # noqa: E402  (c1_confirm과 src 경로도 설정)
from b_policies import (COEF, NEVER, best_candidate, budgeted_verify, f1_threshold, label_until,  # noqa: E402
                        supg_count, supg_sample, verify_selected)
from confirm_policies import FLOOR, slack_target  # noqa: E402
from k_policies import T0, select_k_cp  # noqa: E402

c1, NAMES, TARGET, N_CAL, REPS, TOOL_REPS = rk.c1, rk.NAMES, rk.TARGET, rk.N_CAL, rk.REPS, 5
TOOLS = ("splink", "splink_em", "dedupe")
ADOPTED = CODE.parent / "results/k_confirm/confirm.json"
G1_SEEDS = (201, 202, 203, 204, 205)


class Pairs:
    """모든 쿼리와 블록 안 후보의 쌍. 쿼리마다 엔진과 같은 순서(유사도 내림차순, 키 오름차순)로 놓는다."""

    def __init__(self, w, q, left, sim, lab, n_query, exact, exact_ok, family=None):
        self.w, self.q, self.left, self.sim, self.lab, self.n = w, q, left, sim, lab, n_query
        self.exact, self.exact_ok = exact, exact_ok
        self.family = np.array([""] * n_query) if family is None else family
        start = np.searchsorted(q, np.arange(n_query))
        self.j = np.arange(len(q)) - start[q]
        self.keep = sim >= FLOOR
        self.first = np.full(n_query, NEVER)  # 바닥 이상인 참 대응의 순위
        t = np.flatnonzero(lab & self.keep)
        self.first[q[t]] = self.j[t]
        count = np.bincount(q[self.keep], minlength=n_query)
        self.scan = np.where(self.first < NEVER, self.first + 1, count)  # 한 쿼리에 라벨을 다는 비용
        self.res_of = np.full(n_query, -1)
        self.res_of[w.res] = np.arange(w.n_res)
        r = np.flatnonzero(self.keep & (self.res_of[q] >= 0))  # 잔여 후보 쌍: SUPG(잔여)의 기록
        self.rp = r
        self.rq, self.rj, self.rs, self.rl = self.res_of[q[r]], self.j[r], sim[r], lab[r]
        self.rfirst = self.first[w.res]
        if not (np.array_equal(self.rfirst < NEVER, w.has)
                and np.array_equal(self.rfirst[w.has], w.rank[w.has])
                and np.array_equal(count[w.res], [len(s) for s in w.scores])):
            raise AssertionError("쌍 표가 앞선 실험의 점수 계산과 다름")
        # 전체 적용(supg_all): 정확 식별로 풀린 쿼리마다 쌍 하나를 대리 점수 1로 더한다
        self.ex_lab = np.sort(exact_ok[exact])[::-1]
        a = np.r_[np.ones(w.n_exact), self.rs]
        self.scopes = {"supg_all": (a, np.r_[self.ex_lab, self.rl], w.n_exact),
                       "supg_residual_score": (self.rs, self.rl, 0),
                       "supg_residual_rank": (1 / (1.0 + self.rj), self.rl, 0)}
        self.order = {k: np.argsort(-v[0], kind="stable") for k, v in self.scopes.items()}


def build(data, workload, seed):
    from txagentrag.join.engine import AHRJoinEngine
    p, left, right = c1.profile(data, workload, seed)
    w = rk.KWorkload(p)
    e = AHRJoinEngine(c1.make_contract(seed, c1.COARSE))
    lc, _, _, _, blocks = e._index(left)
    pos = {l.key: i for i, l in enumerate(left)}
    rc = [e.canonicalizer.canonicalize(r.representation) for r in right]
    q, li, sim, lab = [], [], [], []
    for i, r in enumerate(right):
        cand = e._block_candidates(r, blocks)
        v = e.canonicalizer.bulk_tanimoto([lc[l.key] for l in cand], rc[i])
        for s, l in sorted(zip(v, cand), key=lambda z: (-z[0], z[1].key)):
            q.append(i); li.append(pos[l.key]); sim.append(s); lab.append(l.truth_key == r.truth_key)
    fam = np.array(["negative" if r.payload["negative"] else r.payload["family"] for r in right])
    pr = Pairs(w, np.array(q), np.array(li), np.array(sim, float), np.array(lab, bool), len(right),
               p["exact"], p["exact_ok"], fam)
    pr.fields = {side: tool_fields(rows, mols) for side, rows, mols in
                 (("L", left, [lc[l.key] for l in left]), ("R", right, rc))}
    return pr


def tool_fields(rows, mols):
    """도구에 주는 열. 정답과 변형 종류, 짝을 드러내는 원래 키는 넣지 않는다."""
    ik = [m.inchikey or "" for m in mols]
    return {"target": np.array([r.qualifiers["target"] for r in rows]), "inchikey": np.array(ik),
            "connectivity": np.array([k.split("-")[0] for k in ik]),
            "smiles": np.array([m.canonical_smiles or m.raw for m in mols]),
            "fp": np.array([m.fingerprint.ToBitString() if m.fingerprint is not None else "" for m in mols])}


# ---------------------------------------------------------------- 반복 하나
def ahr_run(w, d, goal):
    """보정 표본 d에서 K를 고르고 실행한 결과. 인증하지 못하면 None."""
    m = d[w.has[d]]
    k = select_k_cp(w.truth[m], w.rank[m], goal)
    if k is None:
        return None
    drawn = np.zeros(w.n_res, bool); drawn[d] = True
    hit, calls = w.at_k(T0, k)
    ex = int(calls[~drawn].sum())
    cal = int(w.scan[d].sum())
    got = hit | (drawn & w.has)
    held = w.has & ~drawn
    return dict(verify_limit=k, hit=hit, got=got, drawn=drawn, calibration=cal, residual_execution=ex,
                execution=ex + w.ex_calls, total=cal + ex + w.ex_calls, final=hit[w.has].mean(),
                heldout=hit[held].mean() if held.any() else np.nan)


def outcome(p, got, total):
    """받은 결과의 지표. guaranteed는 SUPG의 보증 대상(바닥 이상 후보 쌍)만 센 전체 재현율이다."""
    w = p.w
    return dict(received_residual_recall=got[w.has].mean(), total_calls=total,
                overall_recall=(w.ex_ok + got.sum()) / (w.ex_pos + w.pos),
                guaranteed_recall=(w.ex_ok + got.sum()) / (w.ex_ok + w.has.sum()))


def supg_run(p, name, s, rng):
    """같은 표본에 원문의 식과 공개 코드의 계수, 관례를 각각 적용한다."""
    w = p.w
    a, lab, ne = p.scopes[name]
    o = p.order[name]
    S, m = supg_sample(a[o], s, rng)
    pick = o[S]
    known = np.zeros(len(a), bool); known[pick] = True
    out = {}
    for variant, coef in COEF.items():
        c = supg_count(a[o], lab[pick], S, m, coef, TARGET, public=variant == "official")
        sel = np.zeros(len(a), bool); sel[o[:c]] = True
        got, ask, done = verify_selected(p.rq, p.rj, p.rl, p.rfirst, w.n_res, sel[ne:], known[ne:])
        # 정확 식별 쌍은 AHR-Join과 같이 다시 확인하지 않는다. 연결 키 확인은 짝이 이미 나온 쿼리에서만 빠진다
        total = int(known.sum()) + ask + int(w.conn[~done].sum()) + w.ex_calls
        out[name + ("" if variant == "paper" else "_official")] = {
            **outcome(p, got, total), "selected": c / len(a), "sample_labels": int(known.sum())}
    return out


def tool_requests(p, ahr, rng):
    """한 반복에서 도구에 맡길 학습 쌍과 점수를 받을 쌍."""
    w = p.w
    drawn_q = np.zeros(p.n, bool); drawn_q[w.res[ahr["drawn"]]] = True
    seen = p.keep & (p.j <= p.first[p.q])  # 라벨을 달 때 실제로 본 쌍
    ver = dict(train=np.flatnonzero(seen & drawn_q[p.q]),
               score=np.flatnonzero((p.res_of[p.q] >= 0) & ~drawn_q[p.q]))
    order = rng.permutation(np.flatnonzero(~drawn_q))
    more, cost = label_until(p.scan, ahr["calibration"], order, ahr["total"])
    lab_q = rng.permutation(np.r_[np.flatnonzero(drawn_q), more])
    cut = int(round(len(lab_q) * 2 / 3))
    train_q, thr_q = np.zeros(p.n, bool), np.zeros(p.n, bool)
    train_q[lab_q[:cut]] = True; thr_q[lab_q[cut:]] = True
    alone = dict(train=np.flatnonzero(seen & train_q[p.q]), score=np.flatnonzero(~train_q[p.q]),
                 threshold_queries=thr_q, test_queries=~train_q & ~thr_q, label_cost=cost)
    return {"verify": ver, "alone": alone}


def eval_verify(p, ahr, idx, score):
    w = p.w
    got, asked = budgeted_verify(p.res_of[p.q[idx]], p.lab[idx], score, p.sim[idx], ahr["execution"], w.n_res)
    held = w.has & ~ahr["drawn"]
    return dict(heldout_final_recall=got[held].mean(), diff=ahr["heldout"] - got[held].mean(), verify_calls=asked,
                within_budget=asked <= ahr["execution"], family=by_family(p, got, held))


def by_family(p, got, mask):
    f = p.family[p.w.res]
    return {k: [int((got & mask & (f == k)).sum()), int((mask & (f == k)).sum())] for k in sorted(set(f[mask]))}


def eval_alone(p, ahr, req, idx, score):
    b = best_candidate(p.q[idx], score, p.sim[idx])
    bq, bs, bl = p.q[idx][b], score[b], p.lab[idx][b]
    t = req["threshold_queries"][bq]
    thr = f1_threshold(bs[t], bl[t], int((p.first[req["threshold_queries"]] < NEVER).sum()))
    test = req["test_queries"]
    link = test[bq] & (bs >= thr)
    none = test & (p.family == "negative")
    has = test & (p.first < NEVER)
    hit = np.zeros(p.n, bool); hit[p.w.res] = ahr["hit"]
    a_link, a_ok = test & (p.exact | hit), test & (p.exact_ok | hit)
    prec = bl[link].mean() if link.any() else np.nan
    a_prec = a_ok.sum() / a_link.sum() if a_link.any() else np.nan
    return dict(precision=prec, ahr_precision=a_prec, diff=a_prec - prec, linked=int(link.sum()),
                test_queries=int(test.sum()), recall=bl[link & (p.first[bq] < NEVER)].sum() / max(1, has.sum()),
                false_link_rate=none[bq[link]].sum() / max(1, none.sum()),
                ahr_false_link_rate=(a_link & none).sum() / max(1, none.sum()),
                label_cost=req["label_cost"], within_budget=req["label_cost"] <= ahr["total"])


def mean_of(rows):
    out = {}
    for k in (rows[0] if rows else ()):
        if k == "family":
            fam = Counter(); tot = Counter()
            for r in rows:
                for f, (x, n) in r[k].items():
                    fam[f] += x; tot[f] += n
            out[k] = {f: fam[f] / tot[f] for f in sorted(tot)}
        elif k == "within_budget":
            out[k] = bool(all(r[k] for r in rows))
        else:
            v = np.array([r[k] for r in rows], float)
            out[k] = float(np.nanmean(v)) if not np.isnan(v).all() else None
    return out


def compare(p, seed, reps, tool_reps, scorer):
    """작업부하 하나의 모든 비교. scorer(p, requests)는 요청마다 도구별 점수를 돌려준다(None이면 도구를 뺀다)."""
    w = p.w
    draws = np.random.default_rng([seed, 1])  # 앞선 REQ-10 실험과 같은 보정 표본
    r_supg, r_tool = np.random.default_rng([seed, 9]), np.random.default_rng([seed, 11])
    goal = slack_target(w.n_exact, w.n_res)
    rows, pairs, limits, own, req = {}, {}, Counter(), [], []
    for rep in range(reps):
        d = w.draw(draws, N_CAL)
        cal = int(w.scan[d].sum())
        ahr = ahr_run(w, d, TARGET)
        res = {}
        for name in p.scopes:
            res.update(supg_run(p, name, cal, r_supg))
        sl = ahr_run(w, d, goal)
        if sl is not None:
            res["slack_e2e"] = outcome(p, sl["got"], sl["total"])
        for k, v in res.items():
            rows.setdefault(k, []).append(v)
        if ahr is None:
            continue
        limits[str(ahr["verify_limit"])] += 1
        mine = outcome(p, ahr["got"], ahr["total"])
        own.append({**mine, **{k: ahr[k] for k in ("final", "heldout", "calibration", "execution")},
                    "family": by_family(p, ahr["hit"], w.has & ~ahr["drawn"])})
        for k, v in res.items():
            pairs.setdefault(k, []).append(dict(
                diff=mine["received_residual_recall"] - v["received_residual_recall"],
                cost_increase=mine["total_calls"] / v["total_calls"] - 1))
        if rep < tool_reps:
            req.append((rep, ahr, tool_requests(p, ahr, r_tool)))
    out = {"sizes": dict(exact=w.n_exact, residual=w.n_res, residual_true=int(w.has.sum()), pairs=len(p.q),
                         residual_pairs=len(p.rq), below_floor=w.pos - int(w.has.sum())),
           "certified_rate": len(own) / reps, "limits": dict(sorted(limits.items())), "slack_goal": goal,
           "e2e_select": mean_of(own),
           "methods": {k: {**mean_of(v), "certified_rate": len(v) / reps,
                           "below_target": sum(x["guaranteed_recall"] < TARGET for x in v) / reps}
                       for k, v in rows.items()},
           "pairs": {k: mean_of(v) for k, v in pairs.items()}}
    ver, alone = {}, {}
    scores, info = scorer(p, req) if scorer and req else ({}, {})
    for rep, ahr, rq in req:
        ver.setdefault("tanimoto", []).append(eval_verify(p, ahr, rq["verify"]["score"], p.sim[rq["verify"]["score"]]))
        for tool in {k[0] for k in scores}:
            ver.setdefault(tool, []).append(eval_verify(p, ahr, rq["verify"]["score"], scores[tool, rep, "verify"]))
            alone.setdefault(tool, []).append(
                eval_alone(p, ahr, rq["alone"], rq["alone"]["score"], scores[tool, rep, "alone"]))
    out["tool_reps"] = len(req)
    out["verify"] = {k: mean_of(v) for k, v in ver.items()}
    out["alone"] = {k: mean_of(v) for k, v in alone.items()}
    out["tool_info"] = info
    return out


# ---------------------------------------------------------------- 도구(별도 가상환경)
def subprocess_scorer(python):
    """요청을 파일로 넘기고 점수를 받는다. 형식은 README_KO.md에 적었다."""
    def run(p, req):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            arrays = {f"{side}_{k}": v for side, f in p.fields.items() for k, v in f.items()}
            arrays.update(pair_q=p.q, pair_l=p.left, pair_sim=p.sim)  # pair_sim은 G4의 대조와 동점 처리에만 쓴다
            for rep, _, rq in req:
                for form in ("verify", "alone"):
                    t = rq[form]["train"]
                    arrays[f"train_{rep}_{form}"] = t
                    arrays[f"label_{rep}_{form}"] = p.lab[t]
                    arrays[f"score_{rep}_{form}"] = rq[form]["score"]
            np.savez(src, **arrays)
            r = subprocess.run([str(python), "-I", str(HERE / "tool_scores.py"), str(src), str(dst)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("tool_scores.py 실패:\n" + r.stderr[-3000:])
            z = np.load(dst, allow_pickle=False)
            info = json.loads(str(z["info"]))
            scores = {(t, int(rep), form): z[f"{t}|{rep}|{form}"] for t in TOOLS for rep, _, _ in req
                      for form in ("verify", "alone")}
        for (t, rep, form), v in scores.items():
            want = next(len(rq[form]["score"]) for r0, _, rq in req if r0 == rep)
            info[t]["all_scored"] = bool(info[t].get("all_scored", True) and len(v) == want and np.isfinite(v).all())
        return scores, info
    return run


# ---------------------------------------------------------------- 실행
def quiet():
    import warnings
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    warnings.filterwarnings("ignore")


def reproduce(job):
    """G1. 이 실행기의 e2e_select가 채택본과 같은지 본다. 다른 방법은 계산하지 않는다."""
    data, wl, seed = job
    quiet()
    w = build(data, wl, seed).w
    old = next(s for s in json.loads(ADOPTED.read_text())["per_seed"] if s["seed"] == seed)["main"][NAMES[wl]]["e2e_select"]
    rng = np.random.default_rng([seed, 1])
    rows = [ahr_run(w, w.draw(rng, N_CAL), TARGET) for _ in range(REPS)]
    ok = [r for r in rows if r is not None]
    mean = lambda k: float(np.nanmean([r[k] for r in ok]))
    new = {"certified_rate": len(ok) / REPS, "final_residual_recall": mean("final"),
           "heldout_final_residual_recall": mean("heldout"), "calibration_calls": mean("calibration"),
           "execution_calls": mean("execution"), "total_calls": mean("total")}
    lim = {k: v for k, v in Counter(str(r["verify_limit"]) for r in ok).items()}
    bad = [k for k, v in new.items() if abs(v - old[k]) > 1e-9 * max(1, abs(old[k]))]
    return dict(workload=wl, seed=seed, match=not bad and lim == old["limits"], differs=bad)


def run_one(job):
    data, wl, seed, reps, tool_reps, python = job
    quiet()
    t0 = time.time()
    p = build(data, wl, seed)
    t1 = time.time()
    out = compare(p, seed, reps, tool_reps, subprocess_scorer(python) if python else None)
    out["seconds"] = {"prepare": round(t1 - t0, 1), "compare": round(time.time() - t1, 1)}
    return seed, NAMES[wl], out


def code_hash():
    files = sorted([*HERE.glob("*.py"), *K_CODE.glob("*.py"), *(HERE.parents[1] / "c1_confirm" / "code").glob("*.py"),
                    *(CODE / "src/txagentrag/join").glob("*.py"), CODE / "experiments/run_v2_mixed_benchmark.py",
                    CODE / "experiments/run_bindingdb_ahr_join.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.relative_to(CODE).as_posix().encode() + b"\0" + f.read_bytes())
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
    ap.add_argument("--mode", choices=("reproduce", "dry", "gates", "confirm"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--tool-python", type=Path, help="Splink와 Dedupe를 설치한 가상환경의 python")
    ap.add_argument("--gates", type=Path, help="confirm에서 필요한 관문 기록(G1, G2, G4)")
    ap.add_argument("--records", type=Path, nargs=3, metavar=("G1", "G2", "G4"), help="gates에서 모을 기록")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if hashlib.sha256(a.data.read_bytes()).hexdigest() != c1.DATA_SHA:
        sys.exit("데이터 해시가 계획서와 다릅니다.")
    if a.output.exists() if a.output else a.mode != "dry":
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오(이전 결과를 덮어쓰지 않음).")
    plan, h = verify_lock()
    head = {"plan_sha256": h, "code_sha256": code_hash(), "data_sha256": c1.DATA_SHA}
    data = str(a.data)
    if a.mode == "reproduce":
        with ProcessPoolExecutor(min(a.jobs, 10)) as ex:
            rows = list(ex.map(reproduce, [(data, k, s) for k in "AB" for s in G1_SEEDS]))
        out = {**head, "all_match": all(r["match"] for r in rows), "rows": rows}
        print(json.dumps(out, ensure_ascii=False, indent=1))
    elif a.mode == "dry":
        jobs, rows = [(data, k, s, REPS, TOOL_REPS, a.tool_python) for k in "AB" for s in c1.PILOT_SEEDS], []
        with ProcessPoolExecutor(min(a.jobs, len(jobs))) as ex:
            for seed, name, o in ex.map(run_one, jobs):
                rows.append(dict(workload=name, seed=seed, seconds=o["seconds"], tools=o["tool_info"]))
                print(name, seed, o["seconds"], "쌍", o["sizes"]["pairs"], "도구 반복", o["tool_reps"],
                      "예산 준수", all(v["within_budget"] for g in ("verify", "alone") for v in o[g].values()),
                      json.dumps(o["tool_info"], ensure_ascii=False))
        if not (a.output and a.tool_python):
            return
        ok = {t: all(r["tools"][t]["max_similarity_error"] <= 1e-6 and r["tools"][t]["all_scored"] for r in rows)
              for t in TOOLS}
        out = {**head, "all_match": all(ok.values()), "tools": ok, "rows": rows}
        print("G4", ok)
    elif a.mode == "gates":
        r = [json.loads(f.read_text(encoding="utf-8")) for f in a.records]
        if any(x["code_sha256"] != head["code_sha256"] for x in r):
            sys.exit("지금 코드로 만든 기록이 아닙니다. 관문을 다시 실행하십시오.")
        out = {**head, **{k: x["all_match"] for k, x in zip(("G1", "G2", "G4"), r)}}
        print(json.dumps(out, indent=1))
    else:
        g = json.loads(a.gates.read_text(encoding="utf-8")) if a.gates else {}
        if not a.tool_python or g.get("code_sha256") != head["code_sha256"] or g.get("plan_sha256") != h \
                or not all(g.get(k) is True for k in ("G1", "G2", "G4")):
            sys.exit("지금 코드와 계획으로 통과한 관문 기록(G1, G2, G4)과 --tool-python이 필요합니다.")
        jobs = [(data, k, s, REPS, TOOL_REPS, a.tool_python) for s in plan["seeds"]["values"] for k in "AB"]
        per = {}
        with ProcessPoolExecutor(a.jobs) as ex:
            for seed, name, o in ex.map(run_one, jobs):
                per.setdefault(seed, {})[name] = o
        out = {**head, "reps": REPS, "tool_reps": TOOL_REPS, "gates": g,
               "per_seed": [{"seed": s, "main": per[s]} for s in plan["seeds"]["values"]]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {a.output}")


if __name__ == "__main__":
    main()
