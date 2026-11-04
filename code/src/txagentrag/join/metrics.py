from __future__ import annotations

from dataclasses import dataclass, asdict
from .models import JoinRecord, JoinResult


@dataclass(frozen=True)
class MatchSafetyMetrics:
    """Pair- and query-level safety metrics for benchmark workloads with known truth labels.

    These metrics are deliberately benchmark-only: ``truth_key`` must not be used by the join
    operator.  ``pair_fpr`` uses all logical left-right pairs as the negative population, whereas
    ``false_discovery_rate`` and ``query_overmerge_rate`` directly quantify unsafe emitted links.
    """

    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    precision: float
    recall: float
    f1: float
    false_discovery_rate: float
    pair_fpr: float
    query_overmerge_rate: float
    exact_pair_accuracy: float

    def as_dict(self):
        return asdict(self)


def evaluate_match_safety(result: JoinResult, left: list[JoinRecord], right: list[JoinRecord]) -> MatchSafetyMetrics:
    left_truth = {x.key: x.truth_key for x in left}
    right_truth = {x.key: x.truth_key for x in right}

    emitted = {(m.left_key, m.right_key) for m in result.matches}
    true_pairs = {
        (l.key, r.key)
        for l in left
        for r in right
        if l.truth_key is not None and r.truth_key is not None and l.truth_key == r.truth_key
    }
    logical = len(left) * len(right)
    tp = len(emitted & true_pairs)
    fp = len(emitted - true_pairs)
    fn = len(true_pairs - emitted)
    tn = max(0, logical - tp - fp - fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fdr = fp / (tp + fp) if tp + fp else 0.0
    pair_fpr = fp / (fp + tn) if fp + tn else 0.0

    fp_right = {rk for lk, rk in emitted if (lk, rk) not in true_pairs}
    query_overmerge = len(fp_right) / len(right) if right else 0.0

    # For one-to-one benchmark rows, exact-pair accuracy measures correctly resolved queries;
    # for many-to-many workloads it is intentionally conservative and should not replace recall.
    best = result.mapping()
    correct_queries = sum(
        1 for r in right
        if best.get(r.key) is not None and left_truth.get(best[r.key]) == right_truth.get(r.key)
    )
    exact_acc = correct_queries / len(right) if right else 0.0
    return MatchSafetyMetrics(tp, fp, fn, tn, precision, recall, f1, fdr, pair_fpr, query_overmerge, exact_acc)
