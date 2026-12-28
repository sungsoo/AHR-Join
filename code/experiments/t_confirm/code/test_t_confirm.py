import json
import random
from pathlib import Path

import run_t_confirm as t


def test_kinds_of_tautomers():
    _, n, f = t.forms("CC(=O)NC1=CC=CC=C1")          # acetanilide: the forms lose the ring or turn the amide into its enol
    assert n > len(f) > 0 and not any(t.RULES["hetero"](*x[1:]) and x[1] < 0 for x in f)
    assert all(t.RULES["any"](*x[1:]) for x in f) and any(not t.RULES["no_enol"](*x[1:]) for x in f)


def test_restricted_choice_falls_back_to_other_changes():
    t.TABLE.clear(); t.RULE = "score"
    assert all(t.alias("CC(=O)NC1=CC=CC=C1", random.Random(i))[1] != "tautomer" for i in range(40))


def test_changed_values_keep_key_and_relation():
    rows = [(f"s{i}", "r", f"o{i % 7}", (("p1", f"v{i % 5}"), ("p2", f"w{i % 3}"))) for i in range(200)]
    left, right = t.changed(rows, 3); a, b = {x[0]: x for x in t.rw.perturb(rows, 3)[1]}, {x[0]: x for x in right}
    ch = [i for i in b if b[i][5].endswith("+changed")]
    assert ch and all(b[i][:4] == a[i][:4] and len(b[i][4]) == len(a[i][4]) and len(set(b[i][4]) - set(a[i][4])) == 1 for i in ch)
    assert all({k for k, _ in b[i][4]} == {k for k, _ in a[i][4]} for i in ch) and all(b[i] == a[i] for i in b if i not in ch)


def test_stored_runs_have_the_right_number_of_queries():
    p = Path(__file__).resolve().parents[4] / "results/t_confirm/chemistry.json"
    if p.exists():
        for r in json.loads(p.read_text())["per_seed"]:
            f = r[r["workload"]]["facts"]; assert f["exact"] + f["residual"] == {"all": 42212, "A": 3545}[r["workload"]]
