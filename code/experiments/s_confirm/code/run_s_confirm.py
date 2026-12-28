#!/usr/bin/env python3
"""s_confirm (experiment 10): scores and keys that ignore tautomers, the fields of the contract, and a sample size that adapts.

  chemistry  similarity "paper" (Morgan, bond orders and hydrogens count) or "skeleton" (Morgan on the heavy-atom graph without bond
             orders), and a last loose key "standard" (none), "tautomer" (RDKit) or "skeleton" (molecular formula and heavy-atom graph).
             The skeleton owes nothing to the generator's rules: a prototropic change moves hydrogens and bonds, not heavy atoms.
  full       the full file with the standard and the skeleton key and either similarity
  forms      the full file with the three more plausible generators of experiment 9, scored by the skeleton similarity
  fields     A and the statements; one field of the contract is changed at a time: goal, floor z0, distance theta - z0
  natural    the same for the four natural pairs and for Abt-Buy with the model number as exact key (model_key.py)
  Every workload is run with three sample sizes on the same random orders: "n100", "eq5" (one per 40 residual queries, at least 100)
  and "pattern": after 100 partners the number of residual partners is estimated from the share of queries with a partner, and
  n = max(100, one per 40 estimated partners). This n depends on the found/not-found pattern only (Supplement, Section S8).

  --mode pilot    old seed, no verdict
  --mode confirm  new seeds; refuses to run if the plan differs from its lock
"""
from __future__ import annotations

import argparse, hashlib, json, math, sys, time, tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]), str(HERE.parents[1] / "delivered"), str(HERE.parents[1] / "t_confirm/code")]
import run_delivered as d  # noqa: E402
import run_t_confirm as rt  # noqa: E402
import run_v2_mixed_benchmark as mix  # noqa: E402
from confirm_policies import cp_table, slack_target  # noqa: E402
from k_policies import LADDER, in_top  # noqa: E402
from model_key import load_with_model_key  # noqa: E402
from source_hash import source_hash  # noqa: E402
from txagentrag.join.canonicalize import MoleculeCanonicalizer  # noqa: E402
from txagentrag.join.engine import AHRJoinEngine  # noqa: E402

rr, rn, rw = d.rr, d.rn, d.rw
MODEL = "Abt-Buy, model number"
SIMS, KEYS = ("paper", "skeleton"), ("standard", "tautomer", "skeleton")
BASE = dict(goal=.95, z0=.10, gap=.01)
FIELDS = [BASE, *({**BASE, "goal": x} for x in (.90, .98)), *({**BASE, "z0": x} for x in (.05, .20)), *({**BASE, "gap": x} for x in (.0, .05))]
_canonicalize, _init, _alias, SKEL, PRINT = MoleculeCanonicalizer.canonicalize, AHRJoinEngine.__init__, mix.mixed_alias, {}, {}


# ---------------------------------------------------------------- the skeleton
def skeleton(text):
    """formula and heavy-atom graph, without bond orders and stereochemistry, of the neutralised largest fragment, or None"""
    if text not in SKEL:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors, rdMolHash
        from rdkit.Chem.MolStandardize import rdMolStandardize
        try:
            m = max(Chem.GetMolFrags(Chem.MolFromSmiles(str(text).strip()), asMols=True), key=lambda x: (x.GetNumHeavyAtoms(), x.GetNumAtoms()))
            m = Chem.Mol(rdMolStandardize.Uncharger().uncharge(m)); Chem.RemoveStereochemistry(m)
            SKEL[text] = rdMolDescriptors.CalcMolFormula(m), rdMolHash.MolHash(m, rdMolHash.HashFunction.ElementGraph)
        except Exception:
            SKEL[text] = None
    return SKEL[text]


def skeleton_print(self, text):
    """canonicalize() with the fingerprint of the heavy-atom graph; keys and everything else stay as they are"""
    c = _canonicalize(self, text)
    if text not in PRINT:
        from rdkit import Chem
        k = skeleton(text); m = Chem.MolFromSmiles(k[1]) if k else None
        PRINT[text] = self._gen.GetFingerprint(m) if m is not None else None
    return replace(c, fingerprint=PRINT[text]) if PRINT[text] is not None else c


class setting:
    """similarity, loose key and generator of one job; restores everything afterwards"""

    def __init__(self, sim, key, rule="any"):
        self.sim, self.key, self.rule = sim, key, rule

    def __enter__(self):
        self.contract = base = rr.c1.make_contract; key = self.key
        MoleculeCanonicalizer.canonicalize = skeleton_print if self.sim == "skeleton" else _canonicalize
        if key != "standard":
            rr.c1.make_contract = lambda *a, **k: replace(base(*a, **k), tautomer_tier="verify_collisions")

        def init(e, *a, **k):
            _init(e, *a, **k)
            if key == "skeleton":
                e.canonicalizer.tautomer_key = lambda t: "|".join(skeleton(t)) if skeleton(t) else None
        AHRJoinEngine.__init__ = init
        if self.rule != "any":
            rt.RULE, mix.mixed_alias = self.rule, rt.alias

    def __exit__(self, *_):
        MoleculeCanonicalizer.canonicalize, AHRJoinEngine.__init__, rr.c1.make_contract, mix.mixed_alias, rt.RULE = _canonicalize, _init, self.contract, _alias, "any"


# ---------------------------------------------------------------- policies
def select(truth, rank, theta, goal):
    ok, kept = np.asarray(truth) >= theta, None; table = cp_table(len(ok), .95)
    for k in LADDER:
        if table[int((ok & in_top(rank, k)).sum())] < goal:
            break
        kept = k
    return kept


def sizes(has, order, residual):
    """n of the three rules on one random order; "pattern" sees only which of the visited queries have a partner"""
    seen = np.cumsum(has[order]); m = int(np.searchsorted(seen, 100)) + 1; partners = residual * 99 / (m - 1)
    return {"n100": 100, "eq5": rr.rule(residual), "pattern": max(100, math.ceil(partners / 40))}, seen


def evaluate(w, dec, rng, reps, goal=.95, z0=.10, gap=.01):
    has, theta = w.has, round(z0 + gap, 4); goals = {"ahr": goal, "slack": slack_target(w.n_exact, w.n_res, goal)}; rows, gaps = {}, {}
    out = {"goal": goal, "z0": z0, "gap": gap, "slack_goal": goals["slack"], "exact": w.n_exact, "wrong_exact": w.n_exact - w.ex_ok, "exact_calls": w.ex_calls, "residual": w.n_res,
           "partners": int(has.sum()), "decidable": int((has & dec).sum()), "below_z0": w.pos - int(has.sum()), "scan": int(w.scan.sum()) + w.ex_calls,
           "rank": {str(k): float((w.rank[has & dec] < k).mean()) for k in (1, 3, 10)} if (has & dec).any() else None, "survival": float((w.tr >= theta)[has].mean()) if has.any() else None,
           "fixed": {str(k): [float(w.at_k(theta, k)[0][has].mean()), int(w.at_k(theta, k)[1].sum()) + w.ex_calls] for k in LADDER} if has.any() else None}
    if has.sum() <= 100:
        return out | {"status": "exhaustive"}
    for _ in range(reps):
        order = rng.permutation(w.n_res); ns, c = sizes(has, order, w.n_res)
        for lab, n in ns.items():
            if n >= has.sum():
                for name in goals:
                    rows.setdefault((lab, name), []).append((1., 1., out["scan"], 0, n))
                continue
            drawn = order[:int(np.searchsorted(c, n)) + 1]; q = drawn[has[drawn]]; seen = np.zeros(w.n_res, bool); seen[drawn] = True; s = int(w.scan[seen].sum())
            num = {}
            for name, g in goals.items():
                k = select(w.truth[q], w.rank[q], theta, g)
                if k is None:
                    rows.setdefault((lab, name), []).append(None); continue
                hit, calls = w.at_k(theta, k); got = has & (hit | seen); num[name] = int(got.sum())
                rows.setdefault((lab, name), []).append((float(got[has].mean()), float(got[has & dec].mean()) if (has & dec).any() else 1., s + int(calls[~seen].sum()) + w.ex_calls, float(hit[has].mean() < g), n))
            if len(num) == 2:
                gaps.setdefault(lab, Counter())[num["ahr"] - num["slack"]] += 1
    for (lab, name), v in rows.items():
        ok = [x for x in v if x]; r = {"certified": len(ok) / reps, "low": sum(x[0] < goal for x in ok) / reps, "wrong": sum(x[3] for x in ok) / reps}
        if ok:
            r |= dict(zip(("recall", "decidable_recall", "calls"), map(float, np.mean([x[:3] for x in ok], 0)))) | {"calls_p10_p90": [float(x) for x in np.percentile([x[2] for x in ok], (10, 90))], "n": float(np.mean([x[4] for x in ok]))}
        out.setdefault(lab, {})[name] = r
    for lab, c in gaps.items():
        out[lab]["more_partners"] = {str(k): v for k, v in sorted(c.items())}      # delivered by "ahr" minus delivered by "slack" on the same sample: how often
    return out | {"status": "sampled"}


# ---------------------------------------------------------------- workloads
def capture(job):
    """the workload and its decidable queries, as rr.chemistry and rr.statements build them"""
    got = {}

    def keep(w, dec, seed, sweep, caps, reps=0):
        got.setdefault("x", []).append((w, np.asarray(dec, bool))); return {}
    old, rr.report = rr.report, keep
    try:
        try:
            job()
        except (KeyError, TypeError):
            if "x" not in got:
                raise
    finally:
        rr.report = old
    return got["x"]


def chemistry(job):
    src, seed, which, sim, key, rule, reps = job; t0 = time.time()
    with setting(sim, key, rule):
        w, dec = capture(lambda: rr.chemistry((src, seed, which, 1)))[0]
    return {"seed": seed, "workload": which, "similarity": sim, "key": key, "generator": rule, **evaluate(w, dec, np.random.default_rng([seed, 31]), reps), "seconds": round(time.time() - t0, 1)}


def at_floor(z, fn):
    """run fn with another floor in all modules that score candidates"""
    mods = [(m, m.FLOOR) for m in (rn, rw, rr.c1)]
    grid = rr.c1.COARSE; rr.c1.COARSE = tuple(t for t in grid if t > z)       # the profile uses the grid only to build a contract
    for m, _ in mods:
        m.FLOOR = z
    try:
        return fn()
    finally:
        rr.c1.COARSE = grid
        for m, f in mods:
            m.FLOOR = f


def fields(job):
    kind, where, seed, reps, only_base = job; t0, out, cache = time.time(), [], {}
    for f in FIELDS[:1] if only_base else FIELDS:
        z = f["z0"]
        if z not in cache:
            if kind == "statements":
                cache[z] = at_floor(z, lambda: capture(lambda: rr.statements((where, seed, 1)))) 
            elif kind == "A":
                cache[z] = at_floor(z, lambda: capture(lambda: rr.chemistry((where, seed, "A", 1))))
            else:
                w = at_floor(z, lambda: d.KWorkload(rn.profile(*(load_with_model_key(where) if kind == MODEL else rn.load(where, kind))))); cache[z] = [(w, np.ones(w.n_res, bool))]
        for i, (w, dec) in enumerate(cache[z][:3 if f is BASE else 1]):
            lab = ("statements", "statements4000", "statements9000")[i] if kind == "statements" else kind
            out.append({"seed": seed, "workload": lab, **evaluate(w, dec, np.random.default_rng([seed, 32, i]), reps, **f)})
    return out + [{"seconds": round(time.time() - t0, 1)}]


def start(keys, table):
    rw.share_keys(keys); rt.TABLE.update(table)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("pilot", "confirm"), required=True); ap.add_argument("--part", choices=("chemistry", "full", "forms", "fields", "natural"), required=True)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(); t0, h, plan = time.time(), None, None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if a.mode == "confirm":
        plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8")); h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if h != json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))["sha256"]:
            sys.exit("plan.toml differs from the lock")
    seeds, reps, src = plan["seeds"]["values"] if plan else [17], 200 if plan else 60, str(a.data / "BindingDB_Kd.csv"); full = seeds[:plan["seeds"]["full_first"] if plan else 1]
    keys, table = {}, {}
    if a.part in ("chemistry", "full", "forms"):
        import pandas as pd
        u = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str)))
        with ProcessPoolExecutor(a.jobs) as ex:
            for part in ex.map(rw.key_chunk, [u[i::200] for i in range(200)]):
                keys |= part
            if a.part == "forms":
                table = {s: t for s, _, t in ex.map(rt.forms, u, chunksize=20) if t}
    fn, jobs = {"chemistry": (chemistry, [(src, s, x, m, k, "any", reps) for s in seeds for x in "AB" for m in SIMS for k in KEYS]),
                "full": (chemistry, [(src, s, "all", m, k, "any", reps) for s in full for m in SIMS for k in ("standard", "skeleton")]),
                "forms": (chemistry, [(src, s, "all", m, k, r, reps) for s in full for r in ("no_enol", "hetero", "score") for k in ("standard", "skeleton") for m in ("skeleton",)]),
                "fields": (fields, [(k, src if k == "A" else str(a.data), s, reps, False) for s in seeds for k in ("A", "statements")]),
                "natural": (fields, [(n, a.data, seeds[0], 2000 if plan else 200, False) for n in (rn.PAIRS if a.mode == "pilot" else (*rn.PAIRS, MODEL))])}[a.part]
    with ProcessPoolExecutor(a.jobs, initializer=start, initargs=(keys, table)) as ex:
        rows = list(ex.map(fn, jobs))
    if fn is fields:
        rows = [r for part in rows for r in part if "seed" in r]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"mode": a.mode, "part": a.part, "plan_sha256": h, **source_hash(__file__, HERE / "model_key.py"), "per_seed": rows}, indent=1))
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
