"""A model number as identity key for the product pair Abt-Buy (experiment 10). The rule was fixed on the format of the names alone,
before any score, rank or recall was computed with it.

Abt writes the model number after the last " - " of the name ("Sony Stereo Audio Receiver - STRDE197"). A query of Buy is linked if one of
its words, or its complete text behind a " - ", equals the model number of exactly one Abt record once punctuation and case are removed.
A model number has at least four characters and a digit.
"""
import re

from run_n_confirm import PAIRS, load, read


def plain(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def is_model(s):
    return len(s) >= 4 and any(c.isdigit() for c in s)


def load_with_model_key(root):
    """like run_n_confirm.load, but the exact key is the model number: every query gets the key of the record that it names"""
    left, right, partners = load(root, "Abt-Buy"); folder = f"{root}/{PAIRS['Abt-Buy'][0]}/raw"
    names = [{r["id"]: r["name"] for r in read(f"{folder}/{t}.csv")} for t in ("tableA", "tableB")]; owner = {}
    for i, _, _ in left:
        m = plain(names[0][i].rsplit(" - ", 1)[1]) if " - " in names[0][i] else ""
        if is_model(m):
            owner.setdefault(m, []).append(i)

    def key(i):
        text = names[1][i]; parts = {plain(w) for w in text.split()} | {plain(p) for p in text.split(" - ")}
        hit = {x for p in parts if is_model(p) for x in owner.get(p, ())}
        return hit.pop() if len(hit) == 1 else None
    return [(i, i, t) for i, _, t in left], [(i, key(i), t) for i, _, t in right], partners
