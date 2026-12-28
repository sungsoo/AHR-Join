#!/usr/bin/env python3
"""t_confirm (experiment 9): how much of the loss depends on the kind of generated change?

Chemistry: the generator of the earlier experiments picks any tautomer of RDKit's enumeration that InChIKey does not unify. Many of these
forms are unusual. Here it may pick only
  no_enol  no aromatic atom is lost and no amide, ester or acid becomes an enol
  hetero   no aromatic atom is lost and the number of sp3 carbon atoms stays the same (hydrogen moves between heteroatoms only)
  score    RDKit's tautomer score is not below that of the structure in the database
"any" is the earlier generator. A molecule without an allowed tautomer gets one of the other changes.
Statements: half of the queries that lose a field also get another value for one remaining qualifier ("changed"). Such a query is
decidable if exactly one left statement of the relation agrees with all its tokens, or with all but one qualifier whose key it also has.
Part "natural_forms" counts the tautomeric variants that the file itself contains, and the generated ones that InChI's own options link.

  --mode pilot    old seed, no verdict
  --mode confirm  new seeds; refuses to run if the plan differs from its lock
"""
from __future__ import annotations

import argparse, hashlib, json, random, sys, time, tomllib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "delivered"))
import run_delivered as d  # noqa: E402  (evaluate() of the runners now reports delivered recall)
import txagentrag.join.workload as wl  # noqa: E402
import run_v2_mixed_benchmark as mix  # noqa: E402

rr, rw = d.rr, d.rw
RULES = {"any": lambda a, s, c, e: True, "no_enol": lambda a, s, c, e: a >= 0 and e <= 0, "hetero": lambda a, s, c, e: a >= 0 and c == 0, "score": lambda a, s, c, e: s >= 0}
TABLE, RULE, _alias = {}, "any", wl.mixed_alias
ENOL = "[#6]=[#6;!a](-[OX2H1,SX2H1])-[#7,OX2,SX2]"      # enol of an amide, ester, acid or their sulfur analogues


def forms(smiles):
    """tautomers that the earlier generator can choose, in its order, with the change in aromatic atoms, score, sp3 carbons and enols"""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize as S
    RDLogger.DisableLog("rdApp.*"); m = Chem.MolFromSmiles(smiles)
    if m is None:
        return smiles, 0, []
    en, pat = S.TautomerEnumerator(), Chem.MolFromSmarts(ENOL); en.SetMaxTautomers(16)
    f = lambda x: (sum(t.GetIsAromatic() for t in x.GetAtoms()), S.TautomerEnumerator.ScoreTautomer(x),
                   sum(t.GetAtomicNum() == 6 and t.GetHybridization() == Chem.HybridizationType.SP3 for t in x.GetAtoms()), len(x.GetSubstructMatches(pat)))
    try:
        base, own, every = wl._ik_block(m), f(m), list(en.Enumerate(m))
        return smiles, len(every), [(Chem.MolToSmiles(t), *(x - y for x, y in zip(f(t), own))) for t in every if wl._ik_block(t) not in (None, base)]
    except Exception:
        return smiles, 0, []


def alias(smiles, rng):
    """mixed_alias() of the earlier generator with a restricted choice; the same random numbers are used"""
    def choose(_mol, r, max_tautomers=16):
        t = [x[0] for x in TABLE.get(smiles, ()) if RULES[RULE](*x[1:])]
        return t[r.randrange(len(t))] if t else None
    keep, wl.perturb_tautomer = wl.perturb_tautomer, choose
    try:
        return _alias(smiles, rng)
    finally:
        wl.perturb_tautomer = keep


def start(keys, table):
    rw.share_keys(keys); TABLE.update(table)


def chemistry(job):
    global RULE
    rule, *rest = job; RULE, mix.mixed_alias = rule, alias
    out = rr.chemistry(tuple(rest)); return {"rule": rule, "workload": rest[2], **out}


# ---------------------------------------------------------------- statements with changed values
def changed(rows, seed):
    left, right = rw.perturb(rows, seed); rng, pool = random.Random(seed + 77), defaultdict(set)
    for _, _, r, _, q in left:
        for k, v in q:
            pool[r, k].add(v)
    pool, out = {k: sorted(v) for k, v in pool.items()}, []
    for i, s, r, o, q, f, neg in right:
        if (s is None or o is None) and q and rng.random() < .5:
            j = rng.randrange(len(q)); k, v = q[j]; other = [x for x in pool.get((r, k), ()) if x != v]
            if other:
                q = tuple(sorted((*q[:j], (k, rng.choice(other)), *q[j + 1:]))); f += "+changed"
        out.append((i, s, r, o, q, f, neg))
    return left, out


def statements(job):
    folder, seed, reps = job; t0 = time.time()
    left, right = changed(rw.load_statements(folder), seed); p = rw.profile(left, right); inv, keyed = defaultdict(set), defaultdict(set)
    for i, s, r, o, q in left:
        for x in rw.tokens(s, o, q, True):
            inv[r, x].add(i)
        for k, _ in q:
            keyed[r, k].add(i)

    def fits(x):
        _, s, r, o, q, *_ = x; main = [inv.get((r, t), set()) for t in rw.tokens(s, o, (), True)]; qs = [(inv.get((r, f"{k}={v}"), set()), keyed.get((r, k), set())) for k, v in q]
        out = set.intersection(*main, *(a for a, _ in qs)) if main or qs else set()
        for j in range(len(qs)):
            out = out | set.intersection(*main, *(a for i, (a, _) in enumerate(qs) if i != j), qs[j][1])
        return len(out)
    p["dec"] = np.array([e or fits(x) == 1 for x, e in zip(right, p["exact"])]); w = d.KWorkload(p); out = {"seed": seed}
    ch = np.array([x[5].endswith("+changed") for x in right])[w.res]; out["changed_share"] = float(ch[w.has].mean())
    out["natural"] = rr.report(w, p["dec"][w.res], seed, False, (), reps)
    for lab, n in (("pi80", 4000), ("pi90", 9000)):
        q = rw.subset(p, np.random.default_rng([seed, 9]), n, 820, 180); v = d.KWorkload(q); out[lab] = rr.report(v, q["dec"][v.res], seed, False, (), reps)
    return out | {"seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------- forms that the file contains
@lru_cache(None)
def canonicalizer():
    from rdkit import RDLogger
    from txagentrag.join.canonicalize import MoleculeCanonicalizer
    RDLogger.DisableLog("rdApp.*"); return MoleculeCanonicalizer()


def ident(s):
    can = canonicalizer(); return s, (can.canonicalize(s).inchikey or "").split("-")[0], can.tautomer_key(s)


def linked(pair):
    """does InChI with its options for keto-enol and 1,5 tautomerism give both forms the same connectivity key?"""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*"); k = []
    for s in pair:
        x = Chem.MolToInchi(Chem.MolFromSmiles(s), options="/KET /15T"); k.append(Chem.InchiToInchiKey(x).split("-")[0] if x else None)
    return k[0] is not None and k[0] == k[1]


def natural_forms(src, molecules, table, enumerated, jobs):
    import pandas as pd
    g = pd.read_csv(src).dropna(subset=["Target_ID"]).drop_duplicates(["Drug_ID", "Target_ID"]); u = sorted(set(g["Drug"].astype(str)))
    with ProcessPoolExecutor(jobs) as ex:
        ids = {s: (a, b) for s, a, b in ex.map(ident, u, chunksize=50) if a and b}
        rng = random.Random(5); some = {k: [(s, rng.choice(t)) for s in rng.sample(sorted(table), len(table)) if (t := [x[0] for x in table[s] if RULES[k](*x[1:])])][:4000] for k in RULES}
        opt = {k: float(np.mean(list(ex.map(linked, v, chunksize=50)))) for k, v in some.items()}
    file, target = defaultdict(set), defaultdict(set)
    for s, (a, b) in ids.items():
        file[b].add(a)
    for s, t in zip(g["Drug"].astype(str), g["Target_ID"].astype(str)):
        if s in ids:
            target[t, ids[s][1]].add(ids[s][0])
    return {"molecules": len(ids), "classes": len(file), "classes_with_several_connectivity_keys": sum(len(x) > 1 for x in file.values()),
            "target_groups": len(target), "target_groups_with_several": sum(len(x) > 1 for x in target.values()),
            "enumerated": enumerated, "allowed": {k: sum(RULES[k](*x[1:]) for v in table.values() for x in v) for k in RULES},
            "molecules_with_an_allowed_form": {k: sum(any(RULES[k](*x[1:]) for x in v) for v in table.values()) for k in RULES},
            "unusual": sum(x[1] < 0 or x[4] > 0 for v in table.values() for x in v), "linked_by_InChI_KET_15T": opt}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("pilot", "confirm"), required=True); ap.add_argument("--part", choices=("chemistry", "statements", "natural_forms"), required=True)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args(); t0, h, plan = time.time(), None, None
    if a.output.exists():
        sys.exit("--output must not exist yet")
    if a.mode == "confirm":
        plan = tomllib.loads((HERE.parent / "plan.toml").read_text(encoding="utf-8")); h = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if h != json.loads((HERE.parent / "plan.lock.json").read_text(encoding="utf-8"))["sha256"]:
            sys.exit("plan.toml differs from the lock")
    seeds, reps, src = plan["seeds"]["values"] if plan else [17], rr.REPS if plan else 50, str(a.data / "BindingDB_Kd.csv")
    if a.part == "statements":
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(statements, [(str(a.data), s, reps) for s in seeds]))
    else:
        import pandas as pd
        u, keys = sorted(set(pd.read_csv(src, usecols=["Drug"])["Drug"].astype(str))), {}
        with ProcessPoolExecutor(a.jobs) as ex:
            f = list(ex.map(forms, u, chunksize=20)); table = {s: t for s, _, t in f if t}
            if a.part == "chemistry":
                for part in ex.map(rw.key_chunk, [u[i::200] for i in range(200)]):
                    keys |= part
        if a.part == "natural_forms":
            rows = natural_forms(src, u, table, sum(n for _, n, _ in f), a.jobs)
        else:
            full = seeds[:plan["seeds"]["full_first"] if plan else 1]
            jobs = [(k, src, s, "all", reps) for s in full for k in RULES] + [(k, src, s, "A", reps) for s in seeds for k in ("no_enol", "hetero")]
            # rr.chemistry replaces the loader for "all" and does not restore it, so each workload gets its own worker processes
            rows = []
            for which in ("all", "A"):
                with ProcessPoolExecutor(a.jobs, initializer=start, initargs=(keys, table)) as ex:
                    rows += list(ex.map(chemistry, [j for j in jobs if j[3] == which]))
            sizes = {w: {r[w]["facts"]["exact"] + r[w]["facts"]["residual"] if w in r else r["all"]["facts"]["exact"] + r["all"]["facts"]["residual"] for r in rows if r["workload"] == w} for w in ("all", "A")}
            if any(len(v) > 1 for v in sizes.values()) or sizes["A"] and max(sizes["A"]) >= min(sizes["all"]):
                sys.exit(f"workload sizes are wrong: {sizes}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"mode": a.mode, "plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "per_seed": rows}, indent=1))
    print("saved", a.output, round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
