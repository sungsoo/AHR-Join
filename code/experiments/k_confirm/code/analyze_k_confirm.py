#!/usr/bin/env python3
"""REQ-10 확인 실험의 관문 G1~G5와 H1~H4 판정. 기준은 잠근 plan.toml, 결론은 PLAN_KO.md 7절의 표를 따른다."""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c1_confirm" / "code"))
from analyze_c1_confirm import ci, holm_levels, p_mean  # noqa: E402

A, B = "A_top20", "B_rank21_60"
AB = (A, B)


def judge(per, plan, engine_ok):
    c = {x["id"]: x["min_effect"] for x in plan["claims"]}

    def cell(ds, m, k):
        return np.array([np.nan if (v := s["main"][ds][m].get(k)) is None else v for s in per], float)

    def pair(ds, m, k):
        return np.array([np.nan if (v := s["main"][ds]["_pairs"][m][k]) is None else v for s in per], float)

    gates = {"G1": {d: float(cell(d, "e2e_select", "certified_final_below").mean()) for d in AB},
             "G2": {d: float(cell(d, "slack_e2e", "certified_overall_below").mean()) for d in AB},
             "G3": {d: float(np.mean([s["main"][d]["_same_threshold_no_limit"] for s in per])) for d in AB},
             "G4": {d: float(cell(d, "e2e_select", "certified_rate").mean()) for d in AB},
             "G5": bool(engine_ok)}
    ok = {"G1": max(gates["G1"].values()) <= .05, "G2": max(gates["G2"].values()) <= .05,
          "G3": min(gates["G3"].values()) == 1.0, "G4": min(gates["G4"].values()) >= .80, "G5": gates["G5"]}
    d1, fin = pair(A, "survival_k3", "diff"), cell(A, "e2e_select", "final_residual_recall")
    cost = {d: cell(d, "e2e_select", "cost_ratio") for d in AB}
    inc = {d: pair(d, "survival_k3", "cost_increase") for d in AB}
    d4 = {d: pair(d, "slack_e2e", "diff") for d in AB}
    data = {"H1": [d1, fin], "H2": list(cost.values()), "H3": list(inc.values()), "H4": list(d4.values())}
    missing = [h for h, v in data.items() if any(np.isnan(x).any() for x in v)]  # 모두 거부한 시드가 있으면 판정하지 않음
    raw = {"H1": lambda: p_mean(d1, 0, "two"), "H2": lambda: max(p_mean(v, c["H2"], "less") for v in cost.values()),
           "H3": lambda: max(p_mean(v, c["H3"], "less") for v in inc.values()),
           "H4": lambda: max(p_mean(v, 0, "two") for v in d4.values())}
    holm = holm_levels({h: 1.0 if h in missing else f() for h, f in raw.items()}, plan["stats"]["alpha"])
    lv = {h: 1 - v["level"] for h, v in holm.items()}
    rej = {h: holm[h]["rejected"] and h not in missing for h in holm}
    sup = {"H1": rej["H1"] and d1.mean() >= c["H1"] and ci(d1, lv["H1"])[0] > 0 and ci(fin, .95)[0] >= .95,
           "H2": rej["H2"] and all(ci(v, lv["H2"])[1] <= c["H2"] for v in cost.values()),
           "H3": rej["H3"] and all(ci(v, lv["H3"])[1] <= c["H3"] for v in inc.values()),
           "H4": rej["H4"] and all(v.mean() >= c["H4"] and ci(v, lv["H4"])[0] > 0 for v in d4.values())}
    sup = {h: bool(v) for h, v in sup.items()}
    est = lambda v, h: {"mean": float(np.mean(v)), "ci": ci(v, lv[h])}
    return {"gates": gates, "gates_passed": ok, "missing": missing, "holm": holm, "supported": sup,
            "estimates": {"H1": {**est(d1, "H1"), "final_recall": float(fin.mean()), "final_ci95": ci(fin, .95)},
                          "H2": {d: est(v, "H2") for d, v in cost.items()},
                          "H3": {d: est(v, "H3") for d, v in inc.items()},
                          "H4": {d: est(v, "H4") for d, v in d4.items()}},
            "conclusion": conclude(ok, sup)}


def conclude(ok, sup):
    if not all(ok.values()):
        return ["판정 보류: 관문 실패(" + ", ".join(k for k, v in ok.items() if not v)
                + "). 원인을 보고하고 원고는 \"후보 생존\" 표현을 유지한다."]
    if not sup["H1"]:
        out = ["새 정의를 넣지 않는다. 원고는 \"후보 생존\"으로 쓰고 최종 재현율을 같은 표에 보고한다."]
    elif not sup["H2"]:
        out = ["후보 생존을 기본으로 두고, 비용이 절반 이하인 조건에서만 새 정의를 권한다."]
    elif not sup["H3"]:
        out = ["새 정의를 쓰되 추가 비용을 앞에 밝히고, 후보 생존 계약을 싼 선택지로 함께 제시한다."]
    else:
        out = ["새 정의를 계약의 기본값으로 하고 추가 비용을 함께 보고한다."]
    out.append("C1을 최종 재현율에서도 확인했다고 쓴다." if sup["H4"]
               else "C1은 후보 생존 기준으로만 쓰고 이 결과를 함께 보고한다.")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
    lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
    r = json.loads(a.results.read_text(encoding="utf-8"))
    if r["plan_sha256"] != lock["sha256"] or [s["seed"] for s in r["per_seed"]] != plan["seeds"]["values"]:
        raise SystemExit("결과의 계획 또는 시드가 잠금과 다릅니다.")
    txt = json.dumps(judge(r["per_seed"], plan, r["engine_check"]["all_match"]), ensure_ascii=False, indent=1)
    if a.output:
        a.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
