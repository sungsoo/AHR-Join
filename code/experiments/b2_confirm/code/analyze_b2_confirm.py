#!/usr/bin/env python3
"""REQ-3 보강 실험의 관문 G1~G4와 R1~R3 판정. 기준은 잠근 plan.toml, 결론은 PLAN_KO.md 7절의 표를 따른다."""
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
VERSUS = {"R1": "splink", "R2": "dedupe", "R3": "tanimoto"}
BLOCKS = {"G1": ("R1", "R2", "R3"), "G2": ("R1", "R2", "R3"), "G3_splink": ("R1",), "G3_dedupe": ("R2",),
          "G4": ("R1", "R2", "R3")}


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
    cert = {d: float(cell(d, "certified_rate").mean()) for d in AB}
    g3 = {t: gate_file.get("G3") is True and every("tool_info", t, "all_scored")
          and all(not np.isnan(e := cell(d, "tool_info", t, "max_similarity_error")).any() and e.max() <= 1e-6 for d in AB)
          for t in ("splink", "dedupe")}
    ok = {"G1": gate_file.get("G1") is True, "G2": gate_file.get("G2") is True,
          "G3_splink": g3["splink"], "G3_dedupe": g3["dedupe"],
          "G4": min(cert.values()) >= .80 and all(every("rank", t, "within_budget") for t in VERSUS.values())}
    data = {h: {d: cell(d, "rank", t, "diff") for d in AB} for h, t in VERSUS.items()}
    missing = [h for h, v in data.items() if any(np.isnan(x).any() for x in v.values())]
    blocked = {h: [g for g, hs in BLOCKS.items() if h in hs and not ok[g]] for h in data}
    skip = {h for h in data if h in missing or blocked[h]}  # 판정하지 않는 가설은 p = 1로 두어 Holm의 세 자리를 유지
    raw = {h: 1.0 if h in skip else max(p_mean(x, -c[h], "greater") for x in v.values()) for h, v in data.items()}
    holm = holm_levels(raw, plan["stats"]["alpha"])
    est = {h: {k: {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)), "ci": ci(x, 1 - holm[h]["level"])}
               for k, x in v.items() if not np.isnan(x).any()} for h, v in data.items()}
    sup = {h: bool(h not in skip and holm[h]["rejected"] and all(e["ci"][0] > -c[h] for e in est[h].values()))
           for h in data}
    return {"gates": {"G4_certified_rate": cert}, "gates_passed": ok, "missing": missing,
            "blocked": {h: b for h, b in blocked.items() if b}, "holm": holm, "supported": sup, "estimates": est,
            "conclusion": {h: conclude(h, sup[h], h in skip, est[h], c[h]) for h in data}}


def conclude(h, sup, skipped, est, eff):
    if skipped:
        return "판정하지 않음. 실패한 관문 또는 빠진 값을 보고한다."
    e = list(est.values())
    if h == "R3":
        if not sup:
            return "보증 때문에 같은 예산에서 덜 찾는다고 쓰고 크기를 밝힌다. 한도 후보를 촘촘히 하는 개선을 새 요구로 제안한다."
        tail = " 평균이 음수인 작업부하는 조금 덜 찾는다고 쓴다." if any(x["mean"] < 0 for x in e) else ""
        return "보증의 값이 재현율 .02 안이라고 쓰고 평균을 그대로 밝힌다." + tail
    if sup:
        more = all(x["mean"] >= eff and x["ci"][0] > 0 for x in e)
        return ("같은 예산을 순위대로 나눈 배분에서 그 도구보다 .02 넘게 덜 찾지 않으며 보증과 거부를 더한다고 쓴다."
                + (" 더 찾는다고도 쓸 수 있다(배분 방식을 함께 밝힌다)." if more else " 더 찾는다고는 쓰지 않는다."))
    if any(x["mean"] <= -eff and x["ci"][1] < 0 for x in e):
        return "찾아내는 힘은 그 도구가 낫다고 쓴다. AHR-Join의 장점은 보증과 거부로 한정하고 도구의 점수를 대리 점수로 쓰는 방안을 제안한다."
    return "우열을 말하지 않고 구간만 보고한다."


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
