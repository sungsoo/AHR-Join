#!/usr/bin/env python3
"""REQ-3 남은 비교의 관문 G1~G5와 H1~H5 판정. 기준은 잠근 plan.toml, 결론은 PLAN_KO.md 7절의 표를 따른다."""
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

AB = ("A_top20", "B_rank21_60")
BLOCKS = {"G1": ("H1", "H2", "H3", "H4", "H5"), "G2": ("H1", "H2"), "G3": ("H1",),
          "G4_splink": ("H3", "H5"), "G4_dedupe": ("H4", "H5"), "G5": ("H3", "H4", "H5")}


def judge(per, plan, gate_file):
    c = {x["id"]: x["min_effect"] for x in plan["claims"]}

    def cell(ds, *path):
        out = []
        for s in per:
            v = s["main"][ds]
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            out.append(np.nan if v is None else v)
        return np.array(out, float)

    every = lambda *path: all(np.all(cell(d, *path) == 1) for d in AB)
    below = {d: float(cell(d, "methods", "supg_all", "below_target").mean()) for d in AB}
    cert = {d: float(cell(d, "certified_rate").mean()) for d in AB}
    g4 = {t: bool(gate_file.get("G4")) and every("tool_info", t, "all_scored")
          and all(np.nanmax(cell(d, "tool_info", t, "max_similarity_error")) <= 1e-6
                  and not np.isnan(cell(d, "tool_info", t, "max_similarity_error")).any() for d in AB)
          for t in ("splink", "dedupe")}
    ok = {"G1": gate_file.get("G1") is True, "G2": gate_file.get("G2") is True, "G3": max(below.values()) <= .05,
          "G4_splink": g4["splink"], "G4_dedupe": g4["dedupe"],
          "G5": min(cert.values()) >= .80 and all(every(f, t, "within_budget") for f in ("verify", "alone")
                                                  for t in ("splink", "dedupe"))}
    data = {"H1": {d: cell(d, "pairs", "supg_all", "diff") for d in AB},
            "H2": {f"{d}/{x}": cell(d, "pairs", f"supg_residual_{x}", "cost_increase") for d in AB for x in ("score", "rank")},
            "H3": {d: cell(d, "verify", "splink", "diff") for d in AB},
            "H4": {d: cell(d, "verify", "dedupe", "diff") for d in AB},
            "H5": {f"{d}/{t}": cell(d, "alone", t, "diff") for d in AB for t in ("splink", "dedupe")}}
    null = {"H1": (0, "two"), "H2": (c["H2"], "less"), "H3": (-c["H3"], "greater"), "H4": (-c["H4"], "greater"),
            "H5": (0, "two")}
    missing = [h for h, v in data.items() if any(np.isnan(x).any() for x in v.values())]
    blocked = {h: [g for g, hs in BLOCKS.items() if h in hs and not ok[g]] for h in data}
    skip = {h for h in data if h in missing or blocked[h]}  # 판정하지 않는 가설은 p = 1로 두어 Holm의 다섯 자리를 유지
    raw = {h: 1.0 if h in skip else max(p_mean(x, *null[h]) for x in v.values()) for h, v in data.items()}
    holm = holm_levels(raw, plan["stats"]["alpha"])
    est = {h: {k: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "ci": ci(x, 1 - holm[h]["level"])}
               for k, x in v.items() if not np.isnan(x).any()} for h, v in data.items()}
    rule = {"H1": lambda e: e["mean"] >= c["H1"] and e["ci"][0] > 0, "H2": lambda e: e["ci"][1] <= c["H2"],
            "H3": lambda e: e["ci"][0] > -c["H3"], "H4": lambda e: e["ci"][0] > -c["H4"],
            "H5": lambda e: e["mean"] >= c["H5"] and e["ci"][0] > 0}
    sup = {h: bool(h not in skip and holm[h]["rejected"] and all(rule[h](e) for e in est[h].values())) for h in data}
    return {"gates": {"G3_below_target": below, "G5_certified_rate": cert}, "gates_passed": ok, "missing": missing,
            "blocked": {h: b for h, b in blocked.items() if b}, "holm": holm, "supported": sup, "estimates": est,
            "conclusion": {h: conclude(h, sup[h], h in skip, est[h], c[h]) for h in data}}


def conclude(h, sup, skipped, est, eff):
    if skipped:
        return "판정하지 않음. 실패한 관문 또는 빠진 값을 보고한다."
    if h == "H1":
        return ("C1의 근거에 공개된 보증 방법을 더한다. SUPG의 결함이 아니라 전체 목표 하나만 준 계약의 성질이라고 쓴다." if sup
                else "C1의 범위를 앞선 두 실험의 방법으로 한정하고 이 결과를 함께 보고한다.")
    if h == "H2":
        if sup:
            return "비용이 더 싸다고 쓴다." if all(e["ci"][1] < 0 for e in est.values()) else "비용이 비슷하다고 쓴다."
        if any(e["ci"][0] > 0 for e in est.values()):
            return "SUPG(잔여)가 더 싸다고 쓴다. 계약은 유지하고 라벨을 고르는 절차의 개선을 새 요구로 제안한다."
        return "비용의 우열을 말하지 않고 구간만 보고한다."
    if h in ("H3", "H4"):
        if sup:
            return "같은 예산에서 도구보다 덜 찾지 않으며 보증과 거부를 더한다고 쓴다."
        if any(e["mean"] <= -eff and e["ci"][1] < 0 for e in est.values()):
            return "찾아내는 힘은 그 도구가 낫다고 쓴다. AHR-Join의 장점은 보증과 거부로 한정한다."
        return "우열을 말하지 않고 구간만 보고한다."
    return ("확인 단계의 필요를 뒷받침하는 근거로 쓴다. oracle이 틀리지 않는다는 조건을 함께 밝힌다." if sup
            else "도구의 점수만으로도 정밀도가 비슷한 조건이 있다고 쓰고 C3의 잘못 합침 주장을 좁힌다.")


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
    txt = json.dumps(judge(r["per_seed"], plan, r["gates"]), ensure_ascii=False, indent=1)
    if a.output:
        a.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
