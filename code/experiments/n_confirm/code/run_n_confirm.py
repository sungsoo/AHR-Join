#!/usr/bin/env python3
"""n_confirm: the unchanged contract on four natural pairs of sources. Protocol and criteria: ../plan.toml (locked).

    python run_n_confirm.py --data DIR --output n_confirm.json      refuses to run if the plan differs from its lock
"""
from __future__ import annotations

import argparse, csv, hashlib, io, json, re, sys, time, tomllib, unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "r_confirm/code"))
from run_r_confirm import CAPS, GOAL, describe, rule, select  # noqa: E402
from confirm_policies import slack_target  # noqa: E402
from k_policies import LADDER, T0  # noqa: E402
from run_k_confirm import KWorkload  # noqa: E402

FLOOR = .10
PAIRS = {"DBLP-ACM": ("dblp_acm", "bib", 1), "DBLP-Scholar": ("dblp_scholar", "bib", 1), "Amazon-Google": ("amazon_google", "product", 1), "Abt-Buy": ("abt_buy", "product", 1)}


def read(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return list(csv.DictReader(io.StringIO(text, newline="")))


def words(s):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower())


def year_of(s):
    """1997 for "1997", "1997.0" and " 1997 "; None if there is no number"""
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return None


def load(root, name):
    """(left, right, partners): records are (id, exact key or None, token set); partners maps a query id to left ids"""
    folder, kind, _ = PAIRS[name]; d = Path(root) / folder
    if folder == "dblp_scholar":
        A, B = read(d / "tableA.csv"), read(d / "tableB.csv")
        links = [(r["ltable_id"], r["rtable_id"]) for p in ("train", "valid", "test") for r in read(d / f"{p}.csv") if r["label"] == "1"]
    else:
        A, B = read(d / "raw/tableA.csv"), read(d / "raw/tableB.csv")
        links = [tuple(r.values()) for r in read(d / "raw/matches.csv")]

    def rec(r):
        title = words(r.get("title") or r.get("name"))
        if kind == "bib":
            year = year_of(r["year"])
            return r["id"], (" ".join(title), year) if title and year else None, frozenset(title + words(r["authors"]))
        return r["id"], (" ".join(title),) if title else None, frozenset(title)
    left, right = [rec(r) for r in A], [rec(r) for r in B]
    assert len({r[0] for r in left}) == len(left) and len({r[0] for r in right}) == len(right)
    li, ri, partners = {r[0] for r in left}, {r[0] for r in right}, {}
    for a, b in links:
        assert a in li and b in ri
        partners.setdefault(b, set()).add(a)
    return left, right, partners


def profile(left, right, partners, chunk=1000):
    """scores, rank of the first partner, and calls of a full scan for every query"""
    pos = {r[0]: i for i, r in enumerate(left)}; by_key = {}
    for i, r in enumerate(left):
        if r[1] is not None:
            by_key.setdefault(r[1], []).append(i)
    vocab = {t: i for i, t in enumerate(sorted({t for r in left for t in r[2]}))}

    def matrix(rows):
        ij = [(i, vocab[t]) for i, r in enumerate(rows) for t in r[2] if t in vocab]
        i, j = zip(*ij) if ij else ((), ())
        return sparse.csr_matrix((np.ones(len(ij)), (i, j)), shape=(len(rows), len(vocab)))
    L, size = matrix(left).T.tocsc(), np.array([len(r[2]) for r in left])
    out, scores = {k: [] for k in ("exact", "exact_ok", "positive", "truth", "rank", "scan_calls", "conn_calls")}, []
    for a in range(0, len(right), chunk):
        part = right[a:a + chunk]; inter = np.asarray((matrix(part) @ L).todense())
        for r, row in zip(part, inter):
            own = {pos[x] for x in partners.get(r[0], ())}; hit = by_key.get(r[1], []) if r[1] is not None else []
            exact, truth, rank, z = len(hit) == 1, np.nan, -1, np.array([])
            if not exact:
                s = row / np.maximum(len(r[2]) + size - row, 1); keep = np.flatnonzero(s >= FLOOR)
                order = keep[np.lexsort((keep, -s[keep]))]; z = s[order]
                at = [k for k, i in enumerate(order) if i in own]
                if at:
                    rank, truth = at[0], z[at[0]]
            for k, v in (("exact", exact), ("exact_ok", exact and hit[0] in own), ("positive", bool(own)), ("truth", truth), ("rank", rank),
                         ("scan_calls", 0 if exact else rank + 1 if rank >= 0 else len(z)), ("conn_calls", 0)):
                out[k].append(v)
            scores.append(z)
    p = {k: np.array(v) for k, v in out.items()}; p["scores"] = scores
    return p


def evaluate(w, rng, n, reps, caps=()):
    goal, m = slack_target(w.n_exact, w.n_res), int(w.has.sum())
    if m <= n:
        return {"status": "exhaustive", "_n": n, "_goal": goal, "partners": m}
    cache, rows, ref = {}, {}, {}

    def outcome(k, drawn):
        if k not in cache:
            hit, calls = w.at_k(T0, k); cache[k] = (float(hit[w.has].mean()), hit, calls, int(calls.sum()))
        r, hit, calls, total = cache[k]; cal = int(w.scan[drawn].sum()); exe = total - int(calls[drawn].sum()) + w.ex_calls
        return dict(k=k, all=r, decidable=None, undecidable=None, overall=float((w.ex_ok + hit.sum()) / (w.ex_pos + w.pos)),
                    cost=(cal + exe) / w.full_calls, calibration=cal, execution=exe)
    for _ in range(reps):
        drawn = w.draw(rng, n); q = drawn[w.has[drawn]]; s, r = w.truth[q], w.rank[q]
        for name, target, cap in (("ahr", GOAL, 0), ("slack", goal, 0), *((f"cap{c}", GOAL, c) for c in caps)):
            k = select(s, r, target, cap); rows.setdefault(name, []).append(None if k is None else outcome(k, drawn))
            if k is None:
                ref.setdefault(name, []).append(int(w.scan[drawn].sum()) + w.ex_calls)
    out = {"status": "sampled"} | {k: describe(v, ref.get(k, [])) for k, v in rows.items()}
    for k, v in rows.items():
        c = np.array([x["cost"] for x in v if x]); out[k]["cost_sd"] = float(c.std(ddof=1)) if len(c) > 1 else None
    out["ahr"]["below_count"] = int(sum(x["all"] < GOAL for x in rows["ahr"] if x)); out["reps"] = reps
    return out | {"_n": n, "_goal": goal, "partners": m}


def run(job):
    root, name, reps, seed = job
    t0 = time.time(); left, right, partners = load(root, name); p = profile(left, right, partners); w = KWorkload(p); rk = w.rank[w.has]
    fixed = {}
    for k in LADDER:
        hit, calls = w.at_k(T0, k); fixed[str(k)] = {"recall": float(hit[w.has].mean()), "calls": int(calls.sum()), "overall": float((w.ex_ok + hit.sum()) / (w.ex_pos + w.pos))}
    out = {"pair": name, "sizes": dict(left=len(left), right=len(right), links=sum(map(len, partners.values())), queries_with_partner=int(p["positive"].sum()),
                                       several_partners=sum(len(v) > 1 for v in partners.values()), exact=w.n_exact, exact_wrong=w.n_exact - w.ex_ok,
                                       exact_wrong_with_partner=int((p["exact"] & ~p["exact_ok"] & p["positive"]).sum()), residual=w.n_res, residual_partners=int(w.has.sum()),
                                       below_floor=w.pos - int(w.has.sum()), full_calls=w.full_calls),
           "exact_share": float(w.ex_pos / (w.ex_pos + w.pos)), "overall_exact_only": float(w.ex_ok / (w.ex_pos + w.pos)),
           "top1": float((rk == 0).mean()), "top3": float((rk < 3).mean()), "survival": float((w.tr >= T0)[w.has].mean()), "fixed": fixed,
           "rule": evaluate(w, np.random.default_rng([seed, 1]), rule(w.n_res), reps, CAPS), "n100": evaluate(w, np.random.default_rng([seed, 2]), 100, reps, CAPS)}
    return out | {"seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    if a.output.exists():
        sys.exit("--output must not exist yet")
    raw = (HERE.parent / "plan.toml").read_bytes(); h = hashlib.sha256(raw).hexdigest(); plan = tomllib.loads(raw.decode())
    if h != json.loads((HERE.parent / "plan.lock.json").read_text())["sha256"]:
        sys.exit("plan.toml differs from the lock")
    files = {str(f.relative_to(a.data)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.data.rglob("*.csv"))}
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(run, [(a.data, n, plan["samples"]["number"], plan["samples"]["seed"]) for n in PAIRS]))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({"plan_sha256": h, "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "data_sha256": files, "pairs": rows}, indent=1))
    print("saved", a.output)


if __name__ == "__main__":
    main()
