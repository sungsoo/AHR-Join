#!/usr/bin/env python3
"""AHR-Join on a synthetic batch; needs no download:  PYTHONPATH=code/src python code/scripts/example_synthetic.py

Statements in 20 blocks. 70% of the queries copy a record exactly; the others get a new subject, so no exact key links them and several records look alike.
"""
import random

from txagentrag.join import AHRJoinEngine, JoinRecord, residual_contract
from txagentrag.join.statements import StatementCanonicalizer, encode

rng, left, right = random.Random(7), [], []
for i in range(4000):
    block, quals = f"relation {i % 20}", [(f"q{k}", rng.randrange(6)) for k in range(3)]
    left.append(JoinRecord(f"L{i}", encode(f"s{i}", f"o{i % 50}", quals), {"target": block}, truth_key=str(i)))      # the block field must be called "target"
    if i < 2000:
        s, o = (f"s{i}", f"o{i % 50}") if i % 10 < 7 else (f"new{i}", f"o{i % 50}")
        right.append(JoinRecord(f"R{i}", encode(s, o, quals), {"target": block}, truth_key=str(i)))

for name, options in (("released contract", {}), ("at most 1 candidate per query", {"max_limit": 1}), ("target .97, n = 200", {"target_recall": .97, "sample_size": 200})):
    result = AHRJoinEngine(residual_contract(random_seed=1, **options), canonicalizer=StatementCanonicalizer()).join(left, right, oracle=lambda a, b: a.truth_key == b.truth_key)
    t = result.trace
    print(f"{name:32} status {t.certificate_status:9} limit {t.selected_verify_limit or 'none':>4}  exact share {t.share_exact:.3f}  "
          f"estimated residual share {t.share_residual_estimate:.3f}  matches {len(result.matches)}  oracle calls {t.calibration_oracle_calls + t.execution_oracle_calls}")
