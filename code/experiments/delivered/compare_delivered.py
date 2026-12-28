#!/usr/bin/env python3
"""Check that the recomputed rho_K equals the stored results, sample by sample mean. Exits with an error otherwise.

One of 40 seeds of plan 2 needs one confirmation of a loose key less than in the stored run (a later correction of the
exact stage); recall is identical. The paper takes calls from the stored files and only delivered recall from here.

    python compare_delivered.py --results ../../../results --delivered ../../../results/delivered
"""
import argparse, json, math, sys
from pathlib import Path

PAIRS = {"statements": "r_confirm/statements.json", "chemistry": "r_confirm/chemistry.json", "full": "r_confirm/full.json",
         "tautomer": "key_baselines/tautomer_split.json", "natural": "n_confirm/n_confirm.json", "k": "k_confirm/confirm.json",
         "w_statements": "w_confirm/statements.json", "w_chemistry": "w_confirm/chemistry.json"}
SAME = {"all": "rho_all", "decidable": "rho_decidable", "undecidable": "rho_undecidable", "overall": "rho_overall", "below": "below_rho", "certified_rate": "certified_rate"}
WALK = ("final_residual_recall", "overall_final_recall", "certified_final_below", "total_calls")


def compare(old, new, path=""):
    """yield (path, difference) for every value that both files hold"""
    if not isinstance(old, dict) or not isinstance(new, dict):
        return
    if "rho_all" in new:
        for a, b in SAME.items():
            if old.get(a) is not None and b in new:
                yield f"{path}/{a}", abs(old[a] - new[b])
        return
    for f in WALK:
        if isinstance(old.get(f), (int, float)) and isinstance(new.get(f), (int, float)):
            yield f"{path}/{f}", abs(old[f] - new[f])
    for k in old.keys() & new.keys():
        yield from compare(old[k], new[k], f"{path}/{k}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True); ap.add_argument("--delivered", type=Path, required=True); a = ap.parse_args(); bad = 0
    for name, stored in PAIRS.items():
        f = a.delivered / f"{name}.json"
        if not f.exists():
            print(f"{name}: missing"); bad += 1; continue
        s = json.loads((a.results / stored).read_text()); old, new = s.get("per_seed") or s["pairs"], json.loads(f.read_text())["per_seed"]
        if name == "tautomer":  # A and B leave fewer than 100 partners: counts only, no sample was drawn
            old = [x for x in old if "all" in x]
        assert len(old) == len(new) and all(x.get("seed") == y.get("seed") and x.get("pair") == y.get("pair") for x, y in zip(old, new)), name
        d = [v for i, (x, y) in enumerate(zip(old, new)) for v in compare(x, y, str(i))]; off = [v for v in d if not v[1] <= 1e-9 and not math.isnan(v[1])]
        calls = [v for v in off if v[0].endswith("total_calls") and v[1] <= 1]; off = [v for v in off if v not in calls]
        print(f"{name}: {len(d)} values compared, {len(off)} differ", off[:3] or "", f"(and {len(calls)} call counts by at most one call, seeds {sorted({v[0].split('/')[0] for v in calls})})" if calls else "")
        bad += len(off) + (not d)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
