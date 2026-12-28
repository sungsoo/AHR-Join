#!/usr/bin/env python3
"""식별 키 비교군과 실제 엔진의 전체 실행(REQ-15, 16). 판정 없는 서술 비교이며 새 시드 601~605를 쓴다.

작업 A(BindingDB 상위 20표적, 3,545행)의 모든 쿼리에 모든 방법을 적용한다. AHR-Join은 배치 안에서 보정 표본을
무작위로 뽑고 그 답을 다시 쓴다. 확인은 한 쿼리에서 정답을 찾으면 멈춘다.
"""
from __future__ import annotations

import argparse, json, sys, time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "k_confirm/code"), str(HERE.parent / "c1_confirm/code"), str(CODE / "src"), str(HERE.parent)]
SEEDS = (601, 602, 603, 604, 605)


def score(mapping, left, right):
    lt = {l.key: l.truth_key for l in left}; have = set(lt.values())
    pos = [r for r in right if r.truth_key in have]
    ok = lambda r: r.key in mapping and lt[mapping[r.key]] == r.truth_key
    good = sum(map(ok, pos)); taut = [r for r in pos if r.payload["family"] == "tautomer"]
    return dict(recall=good / len(pos), precision=good / len(mapping) if mapping else None, wrong_links=len(mapping) - good,
                unmatched_queries=len(right) - len(pos), tautomer_recall=sum(map(ok, taut)) / len(taut),
                unmatched_linked=sum(r.key in mapping for r in right if r.truth_key not in have))


def keys_only(left, right, tiers, verify):
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    can = MoleculeCanonicalizer()
    fn = {"raw": lambda s: s, "inchikey": lambda s: can.canonicalize(s).inchikey,
          "connectivity": lambda s: (can.canonicalize(s).inchikey or "").split("-")[0], "tautomer": can.tautomer_key}
    idx = defaultdict(list)
    for l in left:
        for t in tiers:
            k = fn[t](l.representation)
            if k:
                idx[l.qualifiers["target"], t, k].append(l)
    out, calls = {}, 0
    for r in right:
        seen = set()
        for t in tiers:
            c = [l for l in idx.get((r.qualifiers["target"], t, fn[t](r.representation)), []) if l.key not in seen]
            if not c:
                continue
            if not verify:
                if len(c) == 1:
                    out[r.key] = c[0].key; break
                continue
            hit = None
            for l in sorted(c, key=lambda x: x.key):
                calls += 1; seen.add(l.key)
                if l.truth_key == r.truth_key:
                    hit = l; break
            if hit:
                out[r.key] = hit.key; break
    return out, calls


def run(job):
    data, seed, name = job
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    import run_c1_confirm as c1
    from k_policies import LADDER, T0
    from run_v2_mixed_benchmark import build_mixed
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.models import JoinContract
    left, right, _ = build_mixed(c1.load_rows(data, "A", seed), seed, .12)
    t = time.perf_counter()
    if name in KEYS:
        tiers, verify = KEYS[name]
        m, calls = keys_only(left, right, tiers, verify)
        return seed, name, score(m, left, right) | dict(calls=calls, seconds=time.perf_counter() - t)
    tier, mode = ENGINE[name]
    base = dict(target_recall=.95, confidence=.95, sample_size=100, thresholds=(T0,), coverage_floor=c1.FLOOR,
                random_seed=seed, tautomer_tier=tier, verify_all_approximate=True, max_oracle_candidates=3,
                calibration_success="topk")
    c = JoinContract(**base, verify_limit_ladder=LADDER) if mode == "ahr" else JoinContract(**base, approx_verify_limit=mode)
    res = AHRJoinEngine(c).join(left, right, oracle=lambda a, b: a.truth_key == b.truth_key, calibrate=mode == "ahr")
    tr = res.trace
    out = score(res.mapping(), left, right)
    return seed, name, out | dict(
        calls=tr.calibration_oracle_calls + tr.execution_oracle_calls, calibration_calls=tr.calibration_oracle_calls,
        status=tr.certificate_status, limit=tr.selected_verify_limit, refused_queries=tr.refused_queries,
        share_exact=tr.share_exact, calibration_true=tr.calibration_residual_queries,
        lower_bound=tr.policy_steps[-1].recall_lower_bound if tr.policy_steps else None, seconds=time.perf_counter() - t)


KEYS = {"raw": (("raw",), False), "inchikey": (("raw", "inchikey"), False),
        "connectivity": (("raw", "inchikey", "connectivity"), False),
        "connectivity_verified": (("raw", "inchikey", "connectivity"), True),
        "tautomer": (("raw", "inchikey", "connectivity", "tautomer"), False),
        "tautomer_verified": (("raw", "inchikey", "connectivity", "tautomer"), True)}
ENGINE = {f"{mode_name}_{k}": (tier, mode) for k, tier in (("standard", "off"), ("tautomer", "verify_collisions"))
          for mode_name, mode in (("top3", 3), ("exhaustive", 0), ("ahr", "ahr"))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6); ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오.")
    jobs = [(str(a.data), s, n) for s in a.seeds for n in (*ENGINE, *KEYS)]
    per = defaultdict(dict)
    with ProcessPoolExecutor(a.jobs) as ex:
        for s, n, r in ex.map(run, jobs):
            per[n][s] = r
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"seeds": a.seeds, "methods": per}, indent=1), encoding="utf-8")
    for n, v in per.items():
        g = lambda k: np.mean([x[k] for x in v.values() if x.get(k) is not None] or [np.nan])
        print(f"{n:24s} recall {g('recall'):.4f} taut {g('tautomer_recall'):.3f} prec {g('precision'):.4f} wrong {g('wrong_links'):.1f} "
              f"unm {g('unmatched_linked'):.1f}/{g('unmatched_queries'):.0f} calls {g('calls'):.0f}", {x.get("status") for x in v.values()}, {x.get("limit") for x in v.values()})


if __name__ == "__main__":
    main()
