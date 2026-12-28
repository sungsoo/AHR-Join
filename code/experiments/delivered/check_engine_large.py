#!/usr/bin/env python3
"""Complete runs of the released engine on the two largest workloads (the chemistry file with both rules for n), compared with the experiment runner.

    python check_engine_large.py --data DIR --pairs DIR --output large.json      (some minutes; mostly scores for the runner)
"""
import argparse, json, resource, sys, time
from concurrent.futures import ProcessPoolExecutor
from importlib import util
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "r_confirm/code"), str(HERE.parent / "n_confirm/code"), str(HERE.parents[1] / "src"), str(HERE.parent)]


def module(folder):
    spec = util.spec_from_file_location(f"check_{folder}", HERE.parent / folder / "code/check_engine.py"); m = util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def job(x):
    data, pairs, what = x; from txagentrag.join.engine import AHRJoinEngine
    took, join = [], AHRJoinEngine.join

    def timed(self, *a, **k):
        t = time.time(); r = join(self, *a, **k); took.append(round(time.time() - t, 1)); return r
    AHRJoinEngine.join = timed
    if what.startswith("full"):
        m = module("r_confirm"); from run_bindingdb_ahr_join import load_benchmark
        m.rc.c1.load_rows = lambda d, _w, s: load_benchmark(Path(d), top_targets=10**6, per_target=10**6, seed=s)
        r = m.job((data, "all", 701, 0, 40, "partners" if "partners" in what else "queries"))
    else:
        r = module("n_confirm").compare(Path(pairs), "DBLP-Scholar", 17, 0, 40, "partners")      # n = 100: about 440 residual partners per 100
    return r | {"join_seconds": took[-1], "peak_memory_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--pairs", required=True); ap.add_argument("--output", type=Path, required=True); a = ap.parse_args()
    from source_hash import source_hash
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(job, [(a.data, a.pairs, x) for x in ("full", "full, partners", "scholar")]))
    a.output.write_text(json.dumps(source_hash(__file__) | {"all_match": all(r["match"] for r in out), "runs": out}, indent=1)); print(json.dumps(out, indent=1))
