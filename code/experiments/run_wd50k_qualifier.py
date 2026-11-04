from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def parse(path: Path):
    rows = []
    with path.open() as f:
        for i, line in enumerate(f):
            x = line.strip().split(",")
            if len(x) < 5:
                continue
            quals = tuple((x[j], x[j + 1]) for j in range(3, len(x) - 1, 2))
            rows.append((i, tuple(x[:3]), quals))
    return rows


def score_overlap(q, c):
    qs, cs = set(q), set(c)
    if not qs and not cs:
        return 1.0
    return len(qs & cs) / len(qs | cs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("results/wd50k_qualifier.json"))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = parse(args.data)
    groups = defaultdict(list)
    for row in rows:
        groups[row[1]].append(row)

    evals = []
    for triple, g in groups.items():
        if len(g) < 2:
            continue
        for rid, _, quals in g:
            if len(quals) < 1:
                continue
            # Mask one qualifier pair to emulate an incomplete scientific probe.
            mask = rng.randrange(len(quals))
            query = quals[:mask] + quals[mask + 1 :]
            scores = [(score_overlap(query, cquals), cid) for cid, _, cquals in g]
            scores.sort(key=lambda x: (-x[0], x[1]))
            best_score = scores[0][0]
            tied = [cid for s, cid in scores if abs(s - best_score) < 1e-12]
            qual_correct = 1.0 / len(tied) if rid in tied else 0.0
            entity_correct = 1.0 / len(g)  # all candidates share the same main triple
            evals.append((entity_correct, qual_correct, len(g), len(quals)))

    entity_acc = sum(x[0] for x in evals) / len(evals) if evals else 0.0
    qual_acc = sum(x[1] for x in evals) / len(evals) if evals else 0.0
    payload = {
        "dataset": "WD50K(100) test statements",
        "statements": len(rows),
        "duplicate_triple_groups": sum(1 for g in groups.values() if len(g) >= 2),
        "evaluation_queries": len(evals),
        "entity_only_expected_accuracy": entity_acc,
        "qualifier_aware_expected_accuracy": qual_acc,
        "absolute_gain": qual_acc - entity_acc,
        "seed": args.seed,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
