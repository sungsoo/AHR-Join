#!/usr/bin/env python3
"""확인 실험의 관문과 H1~H4 판정. 기준은 잠근 plan.toml에서 읽고, 결론은 PLAN_KO.md 7절의 표를 따른다."""
from __future__ import annotations

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
AB = ("A_top20", "B_rank21_60")


def ci(x, level):
    x = np.asarray(x, float)
    se = x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * se
    return float(x.mean() - h), float(x.mean() + h)


def p_mean(x, null, side):
    """평균의 t 검정. 산포가 0이면 평균과 기준의 대소로 정한다."""
    x = np.asarray(x, float)
    if x.std(ddof=1) == 0:
        good = {"two": x.mean() != null, "greater": x.mean() > null, "less": x.mean() < null}[side]
        return 0.0 if good else 1.0
    alt = {"two": "two-sided"}.get(side, side)
    return float(stats.ttest_1samp(x, null, alternative=alt).pvalue)


def holm_levels(p, alpha):
    """Holm 순서에 따른 가설별 유의수준. 앞 단계가 기각되지 않으면 뒤 단계도 기각하지 않는다."""
    out, alive, m = {}, True, len(p)
    for i, k in enumerate(sorted(p, key=p.get)):
        a = alpha / (m - i)
        alive = alive and p[k] <= a
        out[k] = {"p": p[k], "level": a, "rejected": alive}
    return out


def judge(per, plan, grid="fine"):
    c = {x["id"]: x["min_effect"] for x in plan["claims"]}
    alpha = plan["stats"]["alpha"]

    def cell(ds, m, k):
        return np.array([s["main"][f"{ds}/{grid}"][m].get(k, np.nan) for s in per], float)

    def diff(ds, m="slack_bas"):
        return np.array([np.nan if (v := s["main"][f"{ds}/{grid}"]["_pairs"][m]["diff"]) is None else v for s in per], float)

    gates = {
        "G1": {ds: float(cell(ds, "ahr_residual", "certified_residual_below").mean()) for ds in AB},
        "G2": {ds: float(cell(ds, "slack_bas", "certified_overall_below").mean()) for ds in AB},
        "G3": float(np.mean([s["main"][f"A_pi00/{grid}"]["_same_threshold_rate"] for s in per])),
        "G4": {ds: float(cell(ds, "ahr_residual", "certified_rate").mean()) for ds in AB}}
    ok = {"G1": max(gates["G1"].values()) <= .05, "G2": max(gates["G2"].values()) <= .05,
          "G3": gates["G3"] == 1.0, "G4": min(gates["G4"].values()) >= .80}
    res = {"grid": grid, "gates": gates, "gates_passed": ok}
    d1, dq = {ds: diff(ds) for ds in AB}, {ds: diff(ds, "bargain_residual") for ds in AB}
    inc = diff("A_pi90") - diff("A_pi50")
    cost = {ds: cell(ds, "ahr_residual", "cost_ratio") for ds in AB}
    slack = {ds: cell(ds, "slack_bas", "residual_recall") for ds in AB}
    missing = [n for n, v in [*((f"H1 {k}", v) for k, v in d1.items()), ("H2", inc), *((f"H4 {k}", v) for k, v in dq.items()),
                              *((f"H3 {k}", v) for k, v in cost.items())] if np.isnan(v).any()]
    res["missing"] = missing  # 모든 반복에서 거부한 시드가 있는 항목. 해당 가설은 판정하지 않는다

    def lacks(h):
        return any(x.startswith(h) for x in missing)

    p = {"H1": 1.0 if lacks("H1") else max(p_mean(v, 0, "two") for v in d1.values()),
         "H2": 1.0 if lacks("H2") else p_mean(inc, 0, "two"),
         "H3": 1.0 if lacks("H3") else max(p_mean(v, c["H3"], "less") for v in cost.values()),
         "H4": 1.0 if lacks("H4") else max(max(p_mean(v, -c["H4"], "greater"), p_mean(v, c["H4"], "less")) for v in dq.values())}
    h = holm_levels(p, alpha)
    lv = {k: 1 - v["level"] for k, v in h.items()}
    one = {ds: bool(not np.isnan(v).any() and v.mean() >= c["H1"] and ci(v, lv["H1"])[0] > 0 and ci(slack[ds], .95)[1] < .95)
           for ds, v in d1.items()}
    sup = {"H1": h["H1"]["rejected"] and all(one.values()),
           "H2": h["H2"]["rejected"] and inc.mean() >= c["H2"] and ci(inc, lv["H2"])[0] > 0,
           "H3": h["H3"]["rejected"] and all(ci(v, lv["H3"])[1] <= c["H3"] for v in cost.values()),
           "H4": h["H4"]["rejected"]}
    res["holm"] = h
    res["supported"] = {k: bool(v) for k, v in sup.items()}
    res["estimates"] = {
        "H1": {ds: {"diff": float(v.mean()), "ci": ci(v, lv["H1"]), "slack_recall": float(slack[ds].mean()),
                    "slack_ci95": ci(slack[ds], .95), "supported_here": one[ds]} for ds, v in d1.items()},
        "H2": {"increase": float(inc.mean()), "ci": ci(inc, lv["H2"])},
        "H3": {ds: {"ratio": float(v.mean()), "ci": ci(v, lv["H3"])} for ds, v in cost.items()},
        "H4": {ds: {"diff": float(v.mean()), "ci": ci(v, 1 - 2 * h["H4"]["level"])} for ds, v in dq.items()}}
    sh = [s["shift"][f"A_to_B/{grid}"]["_pairs"]["slack_bas"]["diff"] for s in per]
    sh = np.array([np.nan if v is None else v for v in sh], float)
    res["shift_diff"] = float(np.nanmean(sh)) if not np.isnan(sh).all() else None
    res["conclusion"] = conclude(ok, sup, one, res["shift_diff"], c["H1"])
    return res


def conclude(ok, sup, one, shift, thr):
    if not all(ok.values()):
        out = ["판정 보류: 관문 실패(" + ", ".join(k for k, v in ok.items() if not v) + "). 원인을 보고한다."]
        return out
    if sup["H1"] and sup["H3"]:
        out = ["C1을 중심 주장으로 유지한다." + ("" if sup["H2"] else " \"정확 식별이 많을수록\"은 쓰지 않는다.")]
    elif sup["H1"]:
        out = ["비용이 절반 이하인 조건에서만 주장한다."]
    elif sum(one.values()) == 1:
        out = [f"{next(k for k, v in one.items() if v)}의 조건으로 한정하고 다른 쪽 결과를 함께 쓴다."]
    elif shift is not None and shift >= thr:
        out = ["이동 조건의 탐색 결과로 한정하고 새 시드로 다시 확인한다."]
    else:
        out = ["C1을 빼고 C2(계약), C3(연산자) 중심으로 좁힌다."]
    if sup["H4"]:
        out.append("BARGAIN(잔여)과 동등하므로 기여를 하한 기법이 아닌 계약으로 한정한다.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
    r = json.loads(a.results.read_text(encoding="utf-8"))
    lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
    if r["plan_sha256"] != lock["sha256"]:
        raise SystemExit("결과가 다른 계획으로 만들어졌습니다.")
    if sorted(s["seed"] for s in r["per_seed"]) != plan["seeds"]["values"]:
        raise SystemExit("결과의 시드가 계획과 다릅니다.")
    out = {"primary": judge(r["per_seed"], plan), "coarse_grid": judge(r["per_seed"], plan, "coarse")}
    txt = json.dumps(out, ensure_ascii=False, indent=1)
    if a.output:
        a.output.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
