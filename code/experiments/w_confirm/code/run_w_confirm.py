#!/usr/bin/env python3
"""w_confirm 실행기. 기준은 ../plan.toml(잠금). 측정 코드는 k_confirm의 것을 그대로 쓴다.

  --mode check  기존 시드에서 실제 엔진과 대조한다. 방법별 결과는 출력하지 않는다.
  --mode statements | chemistry  새 시드를 실행한다. 잠금이나 엔진 대조가 맞지 않으면 거부한다.
"""
from __future__ import annotations

import argparse, hashlib, json, random, sys, time, tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "k_confirm/code"), str(HERE.parents[1] / "c1_confirm/code"),
                str(CODE / "src"), str(CODE / "experiments")]
import run_c1_confirm as c1  # noqa: E402
from confirm_policies import FLOOR, slack_target  # noqa: E402
from k_policies import LADDER, T0, select_k_bargain, select_k_cp  # noqa: E402
from run_k_confirm import KWorkload, paired, summarize  # noqa: E402
from txagentrag.join.statements import StatementCanonicalizer, encode  # noqa: E402

TARGET, N_CAL, REPS = 0.95, 100, 200
FAMILIES = ("same", "drop_qualifier", "drop_object", "drop_subject", "drop_two")
NOISE = (0.0, 0.001, 0.01, 0.05)
BATCH = (250, 500, 1000, 2000, 4000, 8000)


# ---------------------------------------------------------------- 진술 작업부하
def load_statements(folder):
    out = set()
    for part in ("train", "valid", "test"):
        for line in open(Path(folder) / f"wd50k100_{part}.txt", encoding="utf-8"):
            x = line.strip().split(",")
            if len(x) >= 5:
                out.add((x[0], x[1], x[2], tuple(sorted(zip(x[3::2], x[4::2])))))
    return sorted(out)


def perturb(statements, seed, negative=.12):
    """진술은 실제 자료, 필드 누락과 짝 없는 쿼리는 만든 것이다. (left, right) = (번호, s, r, o, 한정자, 유형, 짝 없음)"""
    rng = random.Random(seed)
    left, right = [], []
    for i, (s, r, o, q) in enumerate(statements):
        neg, f = rng.random() < negative, rng.choice(FAMILIES)
        s2, o2, q2 = s, o, list(q)
        if f in ("drop_qualifier", "drop_two"):
            q2.pop(rng.randrange(len(q2)))
        if f == "drop_object" or (f == "drop_two" and rng.random() < .5):
            o2 = None
        elif f in ("drop_subject", "drop_two"):
            s2 = None
        if not neg:
            left.append((i, s, r, o, q))
        right.append((i, s2, r, o2, tuple(q2), f, neg))
    return left, right


def tokens(s, o, q, use_q):
    return ([f"s:{s}"] if s else []) + ([f"o:{o}"] if o else []) + ([f"{k}={v}" for k, v in q] if use_q else [])


def profile(left, right, use_q=True):
    """역색인으로 센 모든 쿼리의 점수와 순위. 엔진과 같은 정확 식별 규칙과 동점 규칙을 쓴다."""
    full, main, inv, size = defaultdict(list), defaultdict(list), defaultdict(list), {}
    for i, s, r, o, q in left:
        t = frozenset(tokens(s, o, q, use_q)); size[i] = len(t)
        full[r, t].append(i); main[s, r, o].append(i)
        for x in t:
            inv[r, x].append(i)
    out = {k: [] for k in ("exact", "exact_ok", "positive", "truth", "rank", "scan_calls", "conn_calls")}
    scores = []
    for i, s, r, o, q, _, neg in right:
        t = frozenset(tokens(s, o, q, use_q))
        hit = None
        if s and o:
            a, b = full.get((r, t), []), main.get((s, r, o), [])
            hit = a[0] if len(a) == 1 else b[0] if len(b) == 1 else None
        truth, rank, z = np.nan, -1, []
        if hit is None:
            c = Counter(j for x in t for j in inv.get((r, x), ()))
            z = sorted((-(n / (len(t) + size[j] - n)), j) for j, n in c.items())
            z = [(-v, j) for v, j in z if -v >= FLOOR]
            for k, (v, j) in enumerate(z):
                if j == i:
                    truth, rank = v, k
                    break
        out["exact"].append(hit is not None); out["exact_ok"].append(hit == i); out["positive"].append(not neg)
        out["truth"].append(truth); out["rank"].append(rank); out["conn_calls"].append(0)
        out["scan_calls"].append(0 if hit is not None else rank + 1 if rank >= 0 else len(z))
        scores.append(np.array([v for v, _ in z]))
    p = {k: np.array(v) for k, v in out.items()}
    p["scores"] = scores
    return p


def subset(p, rng, n_exact, n_true, n_none):
    """잔여를 고정하고 정확 식별 수만 바꾼 작업부하의 재료."""
    res = np.flatnonzero(~p["exact"]); has = ~np.isnan(p["truth"][res])
    keep = np.concatenate([rng.permutation(np.flatnonzero(p["exact"]))[:n_exact],
                           rng.choice(res[has], n_true, replace=False), rng.choice(res[~has], n_none, replace=False)])
    q = {k: v[keep] for k, v in p.items() if k != "scores"}
    q["scores"] = [p["scores"][i] for i in keep]
    return q


# ---------------------------------------------------------------- 측정
def compare(w, rng, reps=REPS, n=N_CAL):
    goal, rows = slack_target(w.n_exact, w.n_res), defaultdict(list)
    for _ in range(reps):
        d = w.draw(rng, n)
        m = d[w.has[d]]; s, r = w.truth[m], w.rank[m]
        for name, k in (("ahr", select_k_cp(s, r, TARGET)), ("slack", select_k_cp(s, r, goal)),
                        ("bargain", select_k_bargain(s, r, TARGET))):
            rows[name].append(None if k is None else w.measure_k(T0, k, d))
    none = np.array([], int)
    out = {k: summarize(v) for k, v in rows.items()}
    out["_pairs"] = {k: paired(rows["ahr"], rows[k]) for k in ("slack", "bargain")}
    out["_slack_goal"] = goal
    out["_fixed"] = {str(k): w.measure_k(T0, k, none) for k in (0, 3)}      # 보정 없이 확인만
    out["_exact_only"] = {"overall_final_recall": w.ex_ok / (w.ex_pos + w.pos), "calls": w.ex_calls}
    out["_sizes"] = dict(exact=w.n_exact, residual=w.n_res, residual_true=int(w.has.sum()),
                         below_floor=w.pos - int(w.has.sum()), full_calls=w.full_calls)
    return out


def noisy(w, rng, e, reps=REPS, n=N_CAL):
    """확인자가 답마다 확률 e로 틀린다. 보정은 처음 '맞다'고 한 후보를 참으로 믿는다. 재현율은 참 정답으로 잰다."""
    size = np.array([len(s) for s in w.scores])
    rank = np.where(w.has, w.rank, 10**9)

    def ask():
        fp = rng.geometric(e, w.n_res) - 1 if e else np.full(w.n_res, 10**9)   # 틀린 후보를 처음 받아들이는 순번
        ok = rng.random(w.n_res) >= e
        first_true = np.where(ok, rank, 10**9)
        fp = np.where(fp >= rank, fp + 1, fp)                                   # 참 대응의 자리는 건너뛴다
        first = np.minimum(fp, first_true)
        return np.where(first < size, first, -1), first_true

    cert = bad = refused = wrong = emitted = 0; rec = []
    for _ in range(reps):
        first, _ = ask()
        order = rng.permutation(w.n_res); seen = order[first[order] >= 0][:n]
        k = select_k_cp(np.ones(len(seen)), first[seen], TARGET) if len(seen) == n else None
        if k is None:
            refused += 1
            continue
        got, true_at = ask()
        lim = np.where(size < k, size, k) if k else size
        out = (got >= 0) & (got < lim); hit = out & (got == true_at)
        r = hit[w.has].mean(); cert += 1; bad += r < TARGET; rec.append(r)
        wrong += int((out & ~hit).sum()); emitted += int(out.sum())
    return dict(error=e, certified_rate=cert / reps, certified_below=bad / reps, refused=refused / reps,
                final_residual_recall=float(np.mean(rec)) if rec else None,
                wrong_link_rate=wrong / emitted if emitted else None)


def run_statements(job):
    folder, seed = job
    t0 = time.time()
    left, right = perturb(load_statements(folder), seed)
    p = profile(left, right); w = KWorkload(p)
    out = {"seed": seed, "main": {"natural": compare(w, np.random.default_rng([seed, 1]))}, "batch": {}}
    for lab, n in (("00", 0), ("50", 1000), ("80", 4000), ("90", 9000)):
        sub = subset(p, np.random.default_rng([seed, 9]), n, 820, 180)
        out["main"][f"pi{lab}"] = compare(KWorkload(sub), np.random.default_rng([seed, 1]))
    q = KWorkload(profile(left, right, use_q=False))
    pos = sum(not x[6] for x in right)
    at = lambda v, k: float((v.ex_ok + v.at_k(T0, k)[0].sum()) / pos)
    out["qualifiers"] = {str(k): {"with": at(w, k), "without": at(q, k)} for k in (1, 3, 10)}
    out["qualifiers"]["exact"] = {"with": [w.n_exact, w.ex_ok], "without": [q.n_exact, q.ex_ok]}
    share = w.has.mean()
    for m in BATCH:
        t = int(round(m * share))
        b = KWorkload(subset(p, np.random.default_rng([seed, 5, m]), 0, t, m - t))
        z = compare(b, np.random.default_rng([seed, 6, m]), 50)
        out["batch"][str(m)] = {"cost_ratio": z["ahr"].get("cost_ratio"), "certified_rate": z["ahr"]["certified_rate"]}
    out["noise"] = [noisy(w, np.random.default_rng([seed, 7, i]), e) for i, e in enumerate(NOISE)]
    out["seconds"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------- 화학 사례(파일 전체)
KEYS = {}      # 왼쪽 분자의 호변이성질체 키. 시드와 무관하므로 한 번만 나눠 계산해 모든 시드가 쓴다


def share_keys(keys):
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    KEYS.update(keys)
    first = MoleculeCanonicalizer.__init__

    def init(self, *a, **k):
        first(self, *a, **k)
        self._tautomer_keys = KEYS
    MoleculeCanonicalizer.__init__ = init


def key_chunk(smiles):
    from rdkit import RDLogger
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    RDLogger.DisableLog("rdApp.*")
    m = MoleculeCanonicalizer()
    return {s: m.tautomer_key(s) for s in smiles}


def run_chemistry(job):
    data, seed = job
    from rdkit import RDLogger
    from run_bindingdb_ahr_join import load_benchmark
    RDLogger.DisableLog("rdApp.*")
    c1.load_rows = lambda d, _w, s: load_benchmark(Path(d), top_targets=10**6, per_target=10**6, seed=s)
    base, out = c1.make_contract, {"seed": seed, "main": {}}
    for tier in ("off", "verify_collisions"):
        t0 = time.time()
        c1.make_contract = lambda *a, **k: replace(base(*a, **k), tautomer_tier=tier)
        w = KWorkload(c1.profile(data, "all", seed)[0])
        name = "standard_keys" if tier == "off" else "tautomer_key"
        out["main"][name] = compare(w, np.random.default_rng([seed, 1]))
        out["main"][name]["_seconds"] = round(time.time() - t0, 1)
    c1.make_contract = base
    return out


# ---------------------------------------------------------------- 엔진 대조
def engine_check(job):
    folder, seed, use_q = job
    from txagentrag.join.engine import AHRJoinEngine
    from txagentrag.join.models import JoinContract, JoinRecord
    st = load_statements(folder)
    rel = Counter(x[1] for x in st)
    st = [x for x in st if 20 <= rel[x[1]] <= 700]
    left, right = perturb(st, seed)
    w = KWorkload(profile(left, right, use_q))
    rec = lambda k, i, s, r, o, q: JoinRecord(f"{k}{i:06d}", encode(s, o, q), {"target": r}, truth_key=str(i))
    L = [rec("L", *x) for x in left]; R = [rec("R", *x[:5]) for x in right]
    d = w.draw(np.random.default_rng([seed, 1]), N_CAL)
    pick = set(w.res[d].tolist())
    cal = [R[i] for i in sorted(pick)]; exe = [x for i, x in enumerate(R) if i not in pick]
    m = d[w.has[d]]; k = select_k_cp(w.truth[m], w.rank[m], TARGET)
    c = JoinContract(target_recall=TARGET, confidence=.95, sample_size=N_CAL, thresholds=(T0,), coverage_floor=FLOOR,
                     qualifier_keys=("target",), qualifier_weight=0.0, random_seed=seed, connectivity_tier="off",
                     verify_all_approximate=True, calibration_success="topk", verify_limit_ladder=LADDER)
    res = AHRJoinEngine(c, canonicalizer=StatementCanonicalizer(use_q)).join(
        L, exe, oracle=lambda a, b: a.truth_key == b.truth_key, calibration_right=cal)
    tr = res.trace
    rest = np.ones(w.n_res, bool); rest[d] = False
    hit, calls = w.at_k(T0, 0 if k is None else k)
    if k is None:
        hit, calls = np.zeros(w.n_res, bool), np.zeros(w.n_res, int)            # 거부: 잔여를 내보내지 않음
    good = sum(a[1:] == b[1:] for b, a in res.mapping().items())
    mine = dict(met=k is not None, limit=k or 0, exact=w.n_exact, execution=int(calls[rest].sum()),
                correct=w.ex_ok + int(hit[rest].sum()))
    eng = dict(met=tr.contract_met, limit=tr.selected_verify_limit if tr.contract_met else 0,
               exact=tr.exact_raw_matches + tr.exact_canonical_matches, execution=tr.execution_oracle_calls, correct=good)
    return dict(seed=seed, qualifiers=use_q, queries=len(R), match=mine == eng, differs=[x for x in mine if mine[x] != eng[x]])


def code_hash():
    ex = CODE / "experiments"
    files = sorted([*HERE.glob("*.py"), *(ex / "k_confirm/code").glob("*.py"), *(ex / "c1_confirm/code").glob("*.py"),
                    *(CODE / "src/txagentrag/join").glob("*.py"), ex / "run_v2_mixed_benchmark.py",
                    ex / "run_bindingdb_ahr_join.py"])
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("check", "statements", "chemistry"), required=True)
    ap.add_argument("--data", type=Path, required=True, help="BindingDB_Kd.csv와 wd50k100_*.txt가 있는 폴더")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--check-file", type=Path)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output에 아직 없는 파일 이름을 지정하십시오.")
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
             for f in [a.data / "BindingDB_Kd.csv", *sorted(a.data.glob("wd50k100_*.txt"))]}
    out = {"code_sha256": code_hash(), "data_sha256": files}
    if a.mode == "check":
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(engine_check, [(str(a.data), s, q) for s in c1.PILOT_SEEDS for q in (True, False)]))
        out |= {"all_match": all(r["match"] for r in rows), "rows": rows}
    else:
        plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8"))
        lock = json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))
        h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        chk = json.loads(a.check_file.read_text(encoding="utf-8")) if a.check_file else {}
        if h != lock["sha256"]:
            sys.exit("plan.toml이 잠금과 다릅니다.")
        if not chk.get("all_match") or chk.get("code_sha256") != out["code_sha256"]:
            sys.exit("지금 코드로 통과한 엔진 대조 결과가 필요합니다(--mode check).")
        seeds = plan["seeds"]["values"] if a.mode == "statements" else plan["seeds"]["values"][:plan["seeds"]["chemistry_first"]]
        fn, src = (run_statements, a.data) if a.mode == "statements" else (run_chemistry, a.data / "BindingDB_Kd.csv")
        keys = {}
        if a.mode == "chemistry":
            import pandas as pd
            u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
            with ProcessPoolExecutor(a.jobs) as ex:
                for part in ex.map(key_chunk, [u[i::200] for i in range(200)]):
                    keys |= part
        with ProcessPoolExecutor(a.jobs, initializer=share_keys, initargs=(keys,)) as ex:
            out |= {"plan_sha256": h, "per_seed": list(ex.map(fn, [(str(src), s) for s in seeds]))}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.mode == "check":
        print(*[json.dumps(r) for r in out["rows"]], sep="\n")
        sys.exit(0 if out["all_match"] else 1)
    print(f"저장: {a.output}")


if __name__ == "__main__":
    main()
