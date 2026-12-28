#!/usr/bin/env python3
"""REQ-3 보강 실험의 실행기. 기준은 ../plan.toml(잠금), 설명은 ../PLAN_KO.md.

  --mode reproduce  관문 G1. 채택한 REQ-10 결과의 시드 201~205를 다시 구해 대조한다.
  --mode check      관문 G2, G3. 시드 301~305에서 한 줄 배분의 값이 채택한 b_confirm 결과와 같은지,
                    도구 연결이 맞는지 본다. 순위 배분의 값은 출력하지도 저장하지도 않는다.
  --mode gates      G1과 check의 기록을 하나로 모은다.
  --mode confirm    새 시드. 잠금, 데이터, 관문 기록 가운데 하나라도 맞지 않으면 거부한다.

b_confirm의 코드는 고치지 않고 불러 쓴다. 도구 연결 코드 tool_scores.py도 그대로다.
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
B_CODE = HERE.parents[1] / "b_confirm" / "code"
sys.path[:0] = [str(HERE), str(B_CODE)]
import run_b_confirm as rn  # noqa: E402
from b2_policies import rank_in_query, ranked_verify  # noqa: E402

c1, NAMES, TARGET, N_CAL, REPS, TOOL_REPS, TOOLS = rn.c1, rn.NAMES, rn.TARGET, rn.N_CAL, rn.REPS, rn.TOOL_REPS, rn.TOOLS
ORDERS = ("tanimoto", *TOOLS)
B_ADOPTED = rn.CODE.parent / "results/b_confirm/confirm.json"
G2_SEEDS = (301, 302, 303, 304, 305)


def eval_rank(p, ahr, idx, score):
    """순위 배분. 예산은 같은 반복에서 AHR-Join이 쓴 실행 호출 수다."""
    w = p.w
    q, tie, lab = p.res_of[p.q[idx]], p.sim[idx], p.lab[idx]
    got, asked = ranked_verify(q, lab, score, tie, ahr["execution"], w.n_res)
    held = w.has & ~ahr["drawn"]
    k = rank_in_query(q, score, tie)[lab]
    return dict(heldout_final_recall=got[held].mean(), diff=ahr["heldout"] - got[held].mean(), verify_calls=asked,
                within_budget=asked <= ahr["execution"], budget_used=asked / ahr["execution"],
                true_at_rank1=float((k == 0).mean()), true_mean_rank=float(k.mean()), family=rn.by_family(p, got, held))


def scorer(python):
    """b_confirm과 같은 요청을 같은 차례로 넘긴다. 도구만 쓰는 형태는 평가하지 않으므로 점수는 한 쌍만 받는다.

    학습 요청의 차례가 Dedupe의 학습 표본 추출에 쓰이므로 요청 자체는 빼지 않는다(관문 G2가 같은 값인지 확인한다).
    """
    def run(p, req):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "in.npz", Path(tmp) / "out.npz"
            arrays = {f"{side}_{k}": v for side, f in p.fields.items() for k, v in f.items()}
            arrays.update(pair_q=p.q, pair_l=p.left, pair_sim=p.sim)
            for rep, _, rq in req:
                for form in ("verify", "alone"):
                    t = rq[form]["train"]
                    arrays[f"train_{rep}_{form}"] = t
                    arrays[f"label_{rep}_{form}"] = p.lab[t]
                    arrays[f"score_{rep}_{form}"] = rq[form]["score"][:None if form == "verify" else 1]
            np.savez(src, **arrays)
            r = subprocess.run([str(python), "-I", str(B_CODE / "tool_scores.py"), str(src), str(dst)],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("tool_scores.py 실패:\n" + r.stderr[-3000:])
            z = np.load(dst, allow_pickle=False)
            info = json.loads(str(z["info"]))
            scores = {(t, rep): z[f"{t}|{rep}|verify"] for t in TOOLS for rep, _, _ in req}
        for (t, rep), v in scores.items():
            want = next(len(rq["verify"]["score"]) for r0, _, rq in req if r0 == rep)
            info[t]["all_scored"] = bool(info[t].get("all_scored", True) and len(v) == want and np.isfinite(v).all())
        return scores, info
    return run


def compare(p, seed, python):
    """작업부하 하나. AHR-Join은 b_confirm과 같은 보정 표본 200개, 도구 비교는 그 가운데 처음 5개를 쓴다."""
    w = p.w
    draws, r_tool = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 11])
    limits, own, req = Counter(), [], []
    for rep in range(REPS):
        ahr = rn.ahr_run(w, w.draw(draws, N_CAL), TARGET)
        if ahr is None:
            continue
        limits[str(ahr["verify_limit"])] += 1
        own.append({k: ahr[k] for k in ("final", "heldout", "calibration", "execution", "total")})
        if rep < TOOL_REPS:
            req.append((rep, ahr, rn.tool_requests(p, ahr, r_tool)))
    scores, info = scorer(python)(p, req) if req else ({}, {})
    rank, glob = {}, {}
    for rep, ahr, rq in req:
        idx = rq["verify"]["score"]
        for t in ORDERS:
            s = p.sim[idx] if t == "tanimoto" else scores[t, rep]
            rank.setdefault(t, []).append(eval_rank(p, ahr, idx, s))
            glob.setdefault(t, []).append(rn.eval_verify(p, ahr, idx, s))
    return {"sizes": dict(exact=w.n_exact, residual=w.n_res, residual_true=int(w.has.sum()), pairs=len(p.q)),
            "certified_rate": len(own) / REPS, "limits": dict(sorted(limits.items())), "e2e_select": rn.mean_of(own),
            "tool_reps": len(req), "rank": {k: rn.mean_of(v) for k, v in rank.items()},
            "global": {k: rn.mean_of(v) for k, v in glob.items()}, "tool_info": info}


def run_one(job):
    data, wl, seed, python = job
    rn.quiet()
    t0 = time.time()
    p = rn.build(data, wl, seed)
    t1 = time.time()
    out = compare(p, seed, python)
    out["seconds"] = {"prepare": round(t1 - t0, 1), "compare": round(time.time() - t1, 1)}
    return seed, NAMES[wl], out


def same_as_adopted(seed, name, out, old):
    """G2. 한 줄 배분의 값과 AHR-Join의 값이 채택한 b_confirm 결과와 같은가."""
    o = old[seed][name]
    close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
    bad = [f"{t}.{k}" for t in ORDERS for k in ("heldout_final_recall", "diff", "verify_calls")
           if not close(out["global"][t][k], o["verify"][t][k])]
    bad += [k for k in ("final", "heldout", "calibration", "execution") if not close(out["e2e_select"][k], o["e2e_select"][k])]
    if out["certified_rate"] != o["certified_rate"] or out["limits"] != o["limits"] or out["tool_reps"] != o["tool_reps"]:
        bad.append("certified")
    return bad


def code_hash():
    h = hashlib.sha256(rn.code_hash().encode())
    for f in sorted(HERE.glob("*.py")):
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
    ap.add_argument("--mode", choices=("reproduce", "check", "gates", "confirm"), required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tool-python", type=Path, help="Splink와 Dedupe를 설치한 가상환경의 python")
    ap.add_argument("--gates", type=Path, help="confirm에서 필요한 관문 기록")
    ap.add_argument("--records", type=Path, nargs=2, metavar=("G1", "CHECK"), help="gates에서 모을 기록")
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    if hashlib.sha256(a.data.read_bytes()).hexdigest() != c1.DATA_SHA:
        sys.exit("데이터 해시가 계획서와 다릅니다.")
    if a.output.exists():
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오(이전 결과를 덮어쓰지 않음).")
    plan, h = verify_lock()
    head = {"plan_sha256": h, "code_sha256": code_hash(), "data_sha256": c1.DATA_SHA}
    data = str(a.data)
    if a.mode == "reproduce":
        with ProcessPoolExecutor(min(a.jobs, 10)) as ex:
            rows = list(ex.map(rn.reproduce, [(data, k, s) for k in "AB" for s in rn.G1_SEEDS]))
        out = {**head, "all_match": all(r["match"] for r in rows), "rows": rows}
        print("G1", out["all_match"])
    elif a.mode == "check":
        old = {s["seed"]: s["main"] for s in json.loads(B_ADOPTED.read_text())["per_seed"]}
        rows = []
        with ProcessPoolExecutor(min(a.jobs, 10)) as ex:
            for seed, name, o in ex.map(run_one, [(data, k, s, a.tool_python) for k in "AB" for s in G2_SEEDS]):
                tools = {t: bool(o["tool_info"][t]["max_similarity_error"] <= 1e-6 and o["tool_info"][t]["all_scored"])
                         for t in TOOLS}
                rows.append(dict(workload=name, seed=seed, differs=same_as_adopted(seed, name, o, old), tools=tools,
                                 seconds=o["seconds"], within_budget=all(v["within_budget"] for v in o["rank"].values())))
                print(json.dumps(rows[-1], ensure_ascii=False))
        out = {**head, "G2": not any(r["differs"] for r in rows), "G3": all(all(r["tools"].values()) for r in rows),
               "rows": rows}
        print("G2", out["G2"], "G3", out["G3"])
    elif a.mode == "gates":
        g1, ck = (json.loads(f.read_text(encoding="utf-8")) for f in a.records)
        if g1["code_sha256"] != head["code_sha256"] or ck["code_sha256"] != head["code_sha256"]:
            sys.exit("지금 코드로 만든 기록이 아닙니다. 관문을 다시 실행하십시오.")
        out = {**head, "G1": g1["all_match"], "G2": ck["G2"], "G3": ck["G3"]}
        print(json.dumps(out, indent=1))
    else:
        g = json.loads(a.gates.read_text(encoding="utf-8")) if a.gates else {}
        if not a.tool_python or g.get("code_sha256") != head["code_sha256"] or g.get("plan_sha256") != h \
                or not all(g.get(k) is True for k in ("G1", "G2", "G3")):
            sys.exit("지금 코드와 계획으로 통과한 관문 기록(G1, G2, G3)과 --tool-python이 필요합니다.")
        per = {}
        with ProcessPoolExecutor(a.jobs) as ex:
            for seed, name, o in ex.map(run_one, [(data, k, s, a.tool_python) for s in plan["seeds"]["values"] for k in "AB"]):
                per.setdefault(seed, {})[name] = o
        out = {**head, "reps": REPS, "tool_reps": TOOL_REPS, "gates": g,
               "per_seed": [{"seed": s, "main": per[s]} for s in plan["seeds"]["values"]]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {a.output}")


if __name__ == "__main__":
    main()
