#!/usr/bin/env python3
"""w_confirm의 H1~H5 판정. 기준은 잠근 plan.toml."""
from __future__ import annotations

import argparse, json, sys, tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "c1_confirm" / "code"))
from analyze_c1_confirm import ci, holm_levels, p_mean  # noqa: E402


def judge(st, ch, plan):
    c = {x["id"]: x["min_effect"] for x in plan["claims"]}
    col = lambda per, f: np.array([np.nan if (v := f(s)) is None else v for s in per], float)
    d1 = col(st, lambda s: s["main"]["pi80"]["_pairs"]["slack"]["diff"])
    vio = {k: col(st, lambda s, k=k: s["main"][k]["ahr"]["certified_final_below"]) for k in ("natural", "pi80")}
    vio |= {k: col(ch, lambda s, k=k: s["main"][k]["ahr"]["certified_final_below"]) for k in ("standard_keys", "tautomer_key")}
    cost = col(st, lambda s: s["main"]["natural"]["ahr"].get("cost_ratio"))
    q = col(st, lambda s: s["qualifiers"]["3"]["with"] - s["qualifiers"]["3"]["without"])
    ex = col(ch, lambda s: s["main"]["tautomer_key"]["_exact_only"]["overall_final_recall"])
    miss = [h for h, v in {"H1": [d1], "H2": vio.values(), "H3": [cost], "H4": [q], "H5": [ex]}.items()
            if any(np.isnan(x).any() for x in v)]

    def p(v, m, side):       # 산포가 0이면 t 검정이 정의되지 않는다. 평균이 기준의 어느 쪽인지로 정한다
        if np.std(v) == 0:
            return 0.0 if (v[0] < m if side == "less" else v[0] > m if side == "greater" else v[0] != m) else 1.0
        return p_mean(v, m, side)
    raw = {"H1": lambda: p(d1, 0, "two"), "H2": lambda: max(p(v, c["H2"], "less") for v in vio.values()),
           "H3": lambda: p(cost, c["H3"], "less"), "H4": lambda: p(q, 0, "two"),
           "H5": lambda: p(1 - ex, 1 - c["H5"], "less")}
    holm = holm_levels({h: 1.0 if h in miss else f() for h, f in raw.items()}, plan["stats"]["alpha"])
    lv = {h: 1 - v["level"] for h, v in holm.items()}
    iv = lambda v, h: [float(v.mean())] * 2 if np.std(v) == 0 else ci(v, lv[h])
    rej = {h: holm[h]["rejected"] and h not in miss for h in holm}
    sup = {"H1": rej["H1"] and d1.mean() >= c["H1"] and iv(d1, "H1")[0] > 0,
           "H2": rej["H2"] and all(iv(v, "H2")[1] <= c["H2"] for v in vio.values()),
           "H3": rej["H3"] and iv(cost, "H3")[1] <= c["H3"],
           "H4": rej["H4"] and q.mean() >= c["H4"] and iv(q, "H4")[0] > 0,
           "H5": rej["H5"] and iv(ex, "H5")[0] > c["H5"]}
    est = lambda v, h: {"mean": float(v.mean()), "ci": iv(v, h)}
    return {"missing": miss, "holm": holm, "supported": {k: bool(v) for k, v in sup.items()},
            "estimates": {"H1": est(d1, "H1"), "H2": {k: est(v, "H2") for k, v in vio.items()}, "H3": est(cost, "H3"),
                          "H4": est(q, "H4"), "H5": est(ex, "H5")}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("statements", type=Path); ap.add_argument("chemistry", type=Path)
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
    lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
    st, ch = (json.loads(f.read_text(encoding="utf-8")) for f in (a.statements, a.chemistry))
    v = plan["seeds"]["values"]
    if not (st["plan_sha256"] == ch["plan_sha256"] == lock["sha256"]) or st["code_sha256"] != ch["code_sha256"] \
            or [s["seed"] for s in st["per_seed"]] != v or [s["seed"] for s in ch["per_seed"]] != v[:plan["seeds"]["chemistry_first"]]:
        raise SystemExit("결과의 계획, 코드 또는 시드가 잠금과 다릅니다.")
    txt = json.dumps(judge(st["per_seed"], ch["per_seed"], plan), ensure_ascii=False, indent=1)
    if a.output:
        a.output.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
