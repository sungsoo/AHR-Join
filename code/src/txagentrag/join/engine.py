from __future__ import annotations

import random
import time
import warnings
from collections import defaultdict
from collections.abc import Callable

from .canonicalize import CanonicalMolecule, MoleculeCanonicalizer
from .models import JoinContract, JoinMatch, JoinRecord, JoinResult, JoinTrace, PolicyStep
from .qualifier import (hard_qualifier_compatible, qualifier_compatibility, reliability_aware_compatible, reliability_weighted_compatibility)
from .stats import calibration_size, clopper_pearson_lower_bound
from .policy import AdaptiveJoinPolicy, JoinPolicyState
from .normalization import normalize_qualifiers

Oracle = Callable[[JoinRecord, JoinRecord], bool]


class AHRJoinEngine:
    """Agentic approximate hyper-relational semantic join.

    The controller calibrates a fingerprint threshold from a sampled query set. It starts with a
    strict threshold and RELAX_BLOCKING until a one-sided exact Clopper-Pearson lower bound satisfies the target
    recall contract. During execution, exact raw/canonical matches bypass approximate scoring;
    ambiguous approximate matches may be escalated to an optional expensive oracle.
    """

    def __init__(self, contract: JoinContract | None = None, *, canonicalizer=None, policy=None) -> None:
        self.contract = contract or JoinContract()
        self.canonicalizer = canonicalizer or MoleculeCanonicalizer()
        self.policy = policy or AdaptiveJoinPolicy()

    def _oracle_consensus(
        self,
        oracle: Oracle,
        left: JoinRecord,
        right: JoinRecord,
        trace: JoinTrace,
        *,
        phase: str,
        block_label: str | None = None,
    ) -> bool | None:
        """Evaluate a precommitted repeated-vote oracle policy.

        ``None`` means that the execution budget cannot fund a complete vote and the caller must
        fail closed. Every underlying oracle invocation is charged; repeated votes mitigate
        independent label noise but do not certify the oracle itself.
        """
        repeats = max(1, int(self.contract.oracle_repeats))
        accept = min(max(float(self.contract.oracle_accept_fraction), 0.0), 1.0)
        if phase == "execution" and self.contract.max_execution_oracle_calls is not None:
            remaining = int(self.contract.max_execution_oracle_calls) - trace.execution_oracle_calls
            if remaining < repeats:
                trace.oracle_budget_exhausted_queries += 1
                return None
        votes: list[bool] = []
        for _ in range(repeats):
            v = bool(oracle(left, right))
            votes.append(v)
            if phase == "calibration":
                trace.calibration_oracle_calls += 1
            else:
                trace.oracle_calls += 1
                trace.execution_oracle_calls += 1
                if block_label is not None:
                    trace.block_oracle_calls[block_label] = trace.block_oracle_calls.get(block_label, 0) + 1
        trace.oracle_consensus_checks += 1
        positives = sum(votes)
        if 0 < positives < repeats:
            trace.oracle_vote_disagreements += 1
        return (positives / repeats) >= accept

    def diagnose_shift(
        self,
        left: list[JoinRecord],
        calibration_right: list[JoinRecord],
        execution_right: list[JoinRecord],
        *,
        ks_threshold: float = 0.20,
        pvalue_threshold: float = 0.01,
    ):
        """Return a label-free proxy-score shift diagnostic.

        This diagnostic does not extend the statistical guarantee. A warning means
        the calibration/execution exchangeability assumption is questionable and
        the previous certificate should not be transported without recalibration
        or exact verification.
        """
        from .shift import diagnose_proxy_shift
        return diagnose_proxy_shift(
            left, calibration_right, execution_right, contract=self.contract,
            canonicalizer=self.canonicalizer, ks_threshold=ks_threshold,
            pvalue_threshold=pvalue_threshold,
        )

    def _index(self, records: list[JoinRecord]):
        canon = {r.key: self.canonicalizer.canonicalize(r.representation) for r in records}
        raw = defaultdict(list)
        can = defaultdict(list)
        ik = defaultdict(list)
        blocks = defaultdict(list)
        for r in records:
            c = canon[r.key]
            raw[c.raw].append(r)
            if c.canonical_smiles:
                can[c.canonical_smiles].append(r)
            if c.inchikey:
                ik[c.inchikey].append(r)
            blocks[self._block_key(r)].append(r)
        # v2 (D3): connectivity index (InChIKey first block) for the stereo-insensitive tier
        conn = defaultdict(list)
        for r in records:
            c = canon[r.key]
            if c.inchikey:
                conn[c.inchikey.split("-")[0]].append(r)
        self._conn_idx = conn
        self._id_idx = (raw, can, ik)
        self._answers = {}
        self._loose, self._target_n = {}, self.contract.sample_size
        self._taut_idx = defaultdict(list)
        if self.contract.tautomer_tier != "off":
            for r in records:
                key = self.canonicalizer.tautomer_key(r.representation)
                if key:
                    self._taut_idx[key].append(r)
        return canon, raw, can, ik, blocks

    def _q(self, r: JoinRecord) -> dict[str, str]:
        return normalize_qualifiers(r.qualifiers) if self.contract.normalize_qualifiers else r.qualifiers

    def _block_key(self, r: JoinRecord):
        if not self.contract.use_qualifier_blocking:
            return ("*",)
        vals = []
        q = self._q(r)
        for k in self.contract.qualifier_keys:
            if k in q and q[k] not in (None, ""):
                vals.append((k, str(q[k]).casefold()))
        # target is the most useful scientific blocker. If no context exists, use global block.
        target = tuple(x for x in vals if x[0] == "target")
        return target or ("*",)

    def _reliability(self) -> dict[str, float]:
        return {str(k): float(v) for k, v in self.contract.qualifier_reliability}

    def _compatible(self, left: dict[str, str], right: dict[str, str]) -> bool:
        if self.contract.soft_qualifier_blocking:
            return reliability_aware_compatible(left, right, self.contract.qualifier_keys, self._reliability(), min_hard_reliability=self.contract.min_hard_reliability)
        return hard_qualifier_compatible(left, right, self.contract.qualifier_keys)

    def _qscore(self, left: dict[str, str], right: dict[str, str]) -> float:
        if self.contract.soft_qualifier_blocking:
            return reliability_weighted_compatibility(left, right, self.contract.qualifier_keys, self._reliability())
        return qualifier_compatibility(left, right, self.contract.qualifier_keys)

    def _block_candidates(self, right: JoinRecord, blocks: dict) -> list[JoinRecord]:
        key = self._block_key(right)
        if key in blocks:
            return blocks[key]
        return blocks.get(("*",), [])

    def _candidate_set(
        self,
        right: JoinRecord,
        block: list[JoinRecord],
        left_canon: dict[str, CanonicalMolecule],
        right_canon: CanonicalMolecule,
        threshold: float,
    ) -> list[tuple[JoinRecord, float, float, float]]:
        compatible = [
            l for l in block
            if self._compatible(self._q(l), self._q(right))
        ]
        if self.contract.use_bulk_similarity:
            fps = self.canonicalizer.bulk_tanimoto(
                [left_canon[l.key] for l in compatible], right_canon
            )
        else:
            fps = [self.canonicalizer.tanimoto(left_canon[l.key], right_canon) for l in compatible]
        fw = max(0.0, float(self.contract.fingerprint_weight))
        qw = max(0.0, float(self.contract.qualifier_weight))
        denom = fw + qw or 1.0
        fw, qw = fw / denom, qw / denom
        out = []
        for l, fp in zip(compatible, fps):
            q = self._qscore(self._q(l), self._q(right))
            score = fw * fp + qw * q
            if fp >= threshold:
                out.append((l, score, q, fp))
        out.sort(key=lambda x: (-x[1], x[0].key))
        return out

    def _calibrate_threshold(
        self,
        left: list[JoinRecord],
        right: list[JoinRecord],
        left_canon: dict[str, CanonicalMolecule],
        right_canon: dict[str, CanonicalMolecule],
        blocks: dict,
        oracle: Oracle | None,
        trace: JoinTrace,
    ) -> float:
        """Choose a threshold with simultaneous candidate-coverage bounds.

        Calibration cost is explicitly accounted for.  Each compatible pair is fingerprint-scored
        once, then the nested threshold family reuses that profile.  Oracle outcomes are cached
        within calibration and queried in descending fingerprint order until the highest-scoring
        true correspondence is found.
        """
        if oracle is None or not right:
            return self.contract.thresholds[0]
        rng = random.Random(self.contract.random_seed)
        pool = list(right)
        rng.shuffle(pool)
        residual_scope = self.contract.calibration_scope == "residual"
        trace.calibration_scope = self.contract.calibration_scope
        # v1/v20 took the first sample_size queries.  v2 residual scope keeps drawing from the shuffled
        # pool until sample_size residual queries are profiled (exact-resolved ones are skipped, label-free).
        sample = pool if residual_scope else pool[: min(self.contract.sample_size, len(pool))]

        # Candidates that the exact stage already asked about and rejected are not asked again.
        oracle_cache: dict[tuple[str, str], bool] = {
            (l.key, key): False for key, (acc, conn, verified) in self._loose.items() if acc is None and verified
            for l in conn[: self.contract.max_oracle_candidates]}

        def cached_oracle(l: JoinRecord, r: JoinRecord) -> bool:
            key = (l.key, r.key)
            if key not in oracle_cache:
                vote = self._oracle_consensus(oracle, l, r, trace, phase="calibration")
                oracle_cache[key] = bool(vote)
            return oracle_cache[key]

        # Profile every calibration query once.  max_true_fp=1 means a deterministic exact path
        # contains a true match; otherwise it is the largest fingerprint score among oracle-true
        # pairs.  None means no true correspondence exists in the qualifier-compatible block.
        # The third entry is the partner's rank in execution order (0-based; -1 when not needed or unknown).
        profiles: list[tuple[float | None, list[float], int]] = []
        target_n = trace.calibration_target = self._target_n
        max_n = target_n + self.contract.max_sample_rounds * self.contract.sample_batch
        cursor = 0

        def profile_more(limit: int) -> None:
            nonlocal cursor
            while cursor < len(sample) and (not residual_scope or len(profiles) < limit):
                r = sample[cursor]; cursor += 1
                res = self._profile_query(r, right_canon, left_canon, blocks, cached_oracle, trace)
                if res is None:  # exact-resolved: excluded under residual scope
                    trace.calibration_excluded_exact += 1
                    continue
                if res[0] is None and (residual_scope or self.contract.mixture_no_truth == "exclude"):
                    # v2 (D3): no oracle-true correspondence exists in the query's block.  Coverage is defined
                    # conditional on a true correspondence existing; such queries are reported separately and
                    # their false-merge risk is measured in execution, not folded into the coverage binomial.
                    trace.calibration_no_truth += 1
                    continue
                profiles.append(res)

        profile_more(target_n)
        if self._residual is not None and self.contract.sample_basis == "partners" and len(profiles) == target_n:
            # Enlarge n from the found/not-found pattern alone.  (n - 1) / (visited - 1) is an unbiased estimate of the share
            # of residual queries with a partner when visiting stops at the n-th partner.
            partners = self._residual * (target_n - 1) / max(1, target_n + trace.calibration_no_truth - 1)
            target_n = trace.calibration_target = calibration_size(
                partners, divisor=self.contract.sample_divisor, minimum=target_n,
                target=self.contract.target_recall, alpha=1 - self.contract.confidence)
            profile_more(target_n)
        if residual_scope and target_n and trace.calibration_no_truth > 4 * target_n:
            warnings.warn(f"calibration scanned {trace.calibration_no_truth} queries without a partner to find {len(profiles)} partners; for "
                          "batches like this one, fix a smaller sample or a larger sample_divisor in the next contract", stacklevel=2)
        # Complete if every unresolved query was visited, whether or not exactly resolved ones follow in the shuffled list.
        self._calibration_exhausted = residual_scope and (cursor >= len(sample) or self._residual is not None and all(
            self._resolved(r, right_canon[r.key]) for r in sample[cursor:]))
        topk = self.contract.calibration_success == "topk"

        def success(max_true_fp, rank, threshold, limit) -> bool:
            return (max_true_fp is not None and max_true_fp >= threshold
                    and (not topk or limit == 0 or rank < limit))

        if self.contract.verify_limit_ladder:
            # REQ-10: fixed sequence over K at the most permissive threshold, largest K first.
            threshold, n = min(self.contract.thresholds), len(profiles)
            mean = sum(sum(1 for fp in s if fp >= threshold) for _, s, _ in profiles) / n if n else 0.0
            kept = None
            for limit in self.contract.verify_limit_ladder:
                k = sum(success(fp, rank, threshold, limit) for fp, _, rank in profiles)
                lb = clopper_pearson_lower_bound(k, n, self.contract.confidence)
                passed = lb >= self.contract.target_recall
                trace.verify_limit_steps.append({"limit": limit, "successes": k, "sampled_queries": n,
                                                 "recall_lower_bound": lb, "passed": passed})
                if passed or kept is None:
                    kept = (limit, k, lb, passed)
                if not passed:
                    break
            limit, k, lb, passed = kept  # the last K that passed, or the first K when nothing passed (refusal)
            trace.selected_verify_limit = limit
            trace.policy_steps.append(PolicyStep(
                threshold=threshold, sampled_queries=n, successes=k, estimated_recall=k / n if n else 0.0,
                recall_lower_bound=lb, mean_candidates=mean,
                action=AdaptiveJoinPolicy.STOP if passed else AdaptiveJoinPolicy.STOP_UNMET,
            ))
            trace.calibration_residual_queries = n
            return threshold

        looks = 1 + max(0, self.contract.max_sample_rounds)
        alpha = (1.0 - self.contract.confidence) / looks  # alpha spending over precommitted looks
        T = max(1, len(self.contract.thresholds))
        per_threshold_confidence = (
            1.0 - alpha / T if (self.contract.simultaneous_bounds and self.contract.bound_procedure == "bonferroni")
            else 1.0 - alpha
        )
        while True:
            chosen = self.contract.thresholds[-1]
            n = len(profiles)
            met = False
            best_est = 0.0
            for idx, threshold in enumerate(self.contract.thresholds):
                successes = 0
                candidate_counts: list[int] = []
                for max_true_fp, scores, rank in profiles:
                    count = sum(1 for fp in scores if fp >= threshold)
                    candidate_counts.append(count)
                    if success(max_true_fp, rank, threshold, self.contract.effective_verify_limit):
                        successes += 1
                est = successes / n if n else 0.0
                best_est = max(best_est, est)
                # Nested thresholds make successes (hence the CP bound) monotone in the threshold, so the
                # first threshold in strict-to-permissive order that meets the target is exactly the
                # strictest threshold certified by fixed-sequence testing from the permissive end.
                lb = clopper_pearson_lower_bound(successes, n, per_threshold_confidence)
                state = JoinPolicyState(
                    threshold=threshold, recall_lower_bound=lb, target_recall=self.contract.target_recall,
                    mean_candidates=(sum(candidate_counts) / n if n else 0.0), sampled_queries=n,
                    is_last_threshold=(idx == len(self.contract.thresholds) - 1),
                )
                decision = self.policy.decide(state)
                trace.policy_steps.append(
                    PolicyStep(
                        threshold=threshold, sampled_queries=n, successes=successes, estimated_recall=est,
                        recall_lower_bound=lb, mean_candidates=(sum(candidate_counts) / n if n else 0.0),
                        action=decision.action,
                    )
                )
                chosen = threshold
                if decision.action == AdaptiveJoinPolicy.STOP:
                    met = True
                    break
            can_sample = (
                not met and trace.sample_rounds < self.contract.max_sample_rounds
                and best_est >= self.contract.target_recall and cursor < len(sample)
            )
            if not can_sample:
                break
            # SAMPLE: the point estimate supports the target but the bound does not; buy one more batch.
            trace.sample_rounds += 1
            trace.policy_steps.append(PolicyStep(
                threshold=chosen, sampled_queries=n, successes=-1, estimated_recall=best_est,
                recall_lower_bound=trace.policy_steps[-1].recall_lower_bound, mean_candidates=0.0,
                action="SAMPLE",
            ))
            profile_more(min(max_n, len(profiles) + self.contract.sample_batch))
        trace.calibration_residual_queries = len(profiles)
        return chosen

    def _connectivity_candidates(self, r: JoinRecord, rc: CanonicalMolecule) -> list[JoinRecord]:
        if self.contract.connectivity_tier == "off":
            return []
        out, seen = [], set()
        pool = list(getattr(self, "_conn_idx", {}).get(rc.inchikey.split("-")[0], [])) if rc.inchikey else []
        if self.contract.tautomer_tier != "off":
            key = self.canonicalizer.tautomer_key(r.representation)
            pool += self._taut_idx.get(key, []) if key else []
        for l in pool:
            if l.key not in seen and self._compatible(self._q(l), self._q(r)):
                seen.add(l.key); out.append(l)
        return out

    def _connectivity_resolve(self, r, rc, oracle, trace, phase, block_label=None):
        """Return (accepted left record or None, candidates, verified?).  Unique matches are accepted unless
        verify_all; collisions are oracle-verified over at most K candidates and fail through otherwise."""
        self._conn_budget_exhausted = False
        conn = self._connectivity_candidates(r, rc)
        if not conn:
            return None, conn, False
        # Safety mode (verify_all_approximate) treats a stereo-insensitive identity like any approximate
        # emission: it must be verified, and a budget shortfall fails closed.
        verify = (len(conn) > 1 or "verify_all" in (self.contract.connectivity_tier, self.contract.tautomer_tier)
                  or self.contract.verify_all_approximate)
        if not verify:
            return conn[0], conn, False
        if oracle is None or (phase == "execution" and not self.contract.enable_execution_oracle):
            return None, conn, True
        for l in conn[: self.contract.max_oracle_candidates]:
            verdict = self._oracle_consensus(oracle, l, r, trace, phase=phase, block_label=block_label) if phase == "execution" \
                else self._oracle_consensus(oracle, l, r, trace, phase=phase)
            if verdict is None:
                self._conn_budget_exhausted = True  # fail closed: do not fall back to an unverified proxy
                break
            if verdict:
                return l, conn, True
        return None, conn, True

    def _resolved(self, r, rc) -> bool:
        """Did the finished exact stage resolve this query?"""
        return self._loose.get(r.key, (None,))[0] is not None or self._unique_exact_match(r, rc, *self._id_idx) is not None

    def _finish_exact_stage(self, right, right_canon, oracle, trace) -> int:
        """Confirm the loose keys of the whole batch before calibration and return the number of unresolved queries."""
        residual = 0
        for r in right:
            rc = right_canon[r.key]
            if self._unique_exact_match(r, rc, *self._id_idx) is not None:
                continue
            if self.contract.connectivity_tier != "off":
                self._loose[r.key] = self._connectivity_resolve(r, rc, oracle, trace, "execution", str(self._block_key(r)))
                if self._loose[r.key][0] is not None:
                    continue
            residual += 1
        return residual

    def _unique_exact_match(
        self, r: JoinRecord, rc: CanonicalMolecule, raw_idx: dict, can_idx: dict, ik_idx: dict
    ) -> JoinRecord | None:
        raw_matches = [l for l in raw_idx.get(rc.raw, []) if self._compatible(self._q(l), self._q(r))]
        if len(raw_matches) == 1:
            return raw_matches[0]
        exact: list[JoinRecord] = []
        if rc.inchikey:
            exact.extend(ik_idx.get(rc.inchikey, []))
        if not exact and rc.canonical_smiles:
            exact.extend(can_idx.get(rc.canonical_smiles, []))
        exact = [l for l in exact if self._compatible(self._q(l), self._q(r))]
        return exact[0] if len(exact) == 1 else None


    def _profile_query(self, r, right_canon, left_canon, blocks, cached_oracle, trace):
        """Profile one calibration query.  Returns (max_true_fp, scores, rank), or None when the query is
        resolved by exact identity and the contract uses residual scope (v2)."""
        residual_scope = self.contract.calibration_scope == "residual"
        rc = right_canon[r.key]
        block = self._block_candidates(r, blocks)
        compatible = [
            l for l in block
            if self._compatible(self._q(l), self._q(r))
        ]
        # INS-v2: the same label-free identity test as execution, so "residual" means one thing in both phases.
        # An ambiguous identity goes on to the connectivity tier (or the proxy path), exactly as in execution.
        if self._unique_exact_match(r, rc, *self._id_idx) is not None:
            return None if residual_scope else (1.0, [1.0], 0)
        if r.key in self._loose:
            if self._loose[r.key][0] is not None:
                return None
        elif self.contract.connectivity_tier != "off":
            conn = self._connectivity_candidates(r, rc)
            if conn:
                verify = (len(conn) > 1 or "verify_all" in (self.contract.connectivity_tier, self.contract.tautomer_tier)
                          or self.contract.verify_all_approximate)
                if not verify or any(cached_oracle(l, r) for l in conn[: self.contract.max_oracle_candidates]):
                    return None if residual_scope else (1.0, [1.0], 0)

        trace.calibration_scored_pairs += len(compatible)
        if self.contract.use_bulk_similarity:
            fp_values = self.canonicalizer.bulk_tanimoto(
                [left_canon[l.key] for l in compatible], rc
            )
        else:
            fp_values = [self.canonicalizer.tanimoto(left_canon[l.key], rc) for l in compatible]
        fp_rows: list[tuple[float, JoinRecord]] = list(zip(fp_values, compatible))
        fp_rows.sort(key=lambda x: (-x[0], x[1].key))
        scores = [fp for fp, _ in fp_rows]
        max_true_fp: float | None = None
        true_rank = -1
        floor = self.contract.effective_floor
        # Mixture scope scans the whole block unless the contract names a floor explicitly.
        use_floor = residual_scope or self.contract.coverage_floor is not None
        cap = self.contract.calibration_scan_cap if residual_scope else None
        capped = False
        for rank, (fp, l) in enumerate(fp_rows):
            # Stop at the score floor z0.  A truth scoring below it is outside the guarantee, so the query is
            # reported as "no retained truth" (coverage is defined conditional on z_r >= z0).  Without an explicit
            # coverage_floor, z0 = min(Theta) under residual scope and mixture scope scans the whole block.
            if use_floor and fp < floor:
                break
            if cap is not None and rank >= cap:
                capped = True  # v16: rank-capped calibration scan
                break
            if cached_oracle(l, r):
                max_true_fp = fp
                self._answers[r.key] = (l, fp)
                if self.contract.calibration_success == "topk":
                    # Execution orders candidates by the combined score, not by fingerprint alone.  Counting every
                    # candidate that is admissible at min(Theta) can only overstate the rank at a stricter
                    # threshold, so the success count is conservative and stays monotone in the threshold.
                    order = self._candidate_set(r, compatible, left_canon, rc, min(self.contract.thresholds))
                    true_rank = next((i for i, item in enumerate(order) if item[0].key == l.key), len(order))
                break
        if not capped:
            self._answers.setdefault(r.key, None)
        if capped and max_true_fp is None and self.contract.calibration_cap_policy == "fail":
            return (-1.0, scores, -1)  # conservative: an unconfirmed query fails at every threshold (theta >= 0)
        return (max_true_fp, scores, true_rank)

    def join(
        self,
        left: list[JoinRecord],
        right: list[JoinRecord],
        *,
        oracle: Oracle | None = None,
        calibrate: bool = True,
        calibration_right: list[JoinRecord] | None = None,
    ) -> JoinResult:
        start = time.perf_counter()
        for side, records in (("left", left), ("right", right)):
            by_key = {r.key: r for r in records}
            if any(by_key[r.key] != r for r in records):
                raise ValueError(f"record keys must be unique; the {side} side uses one key for different records")
        policy_label = getattr(getattr(self.canonicalizer, "policy", None), "label", "legacy")
        fp_family = getattr(self.canonicalizer, "fingerprint_family", "morgan")
        trace = JoinTrace(
            total_queries=len(right),
            total_possible_pairs=len(left) * len(right),
            familywise_confidence=self.contract.confidence,
            bound_method=(("fixed_sequence_clopper_pearson" if self.contract.bound_procedure == "fixed_sequence" else "bonferroni_clopper_pearson")
                          if self.contract.simultaneous_bounds else "clopper_pearson"),
            canonicalization_policy=policy_label,
            contract_commitment=self.contract.commitment_hash(
                fingerprint_family=fp_family, canonicalization_policy=policy_label,
                chemistry_config=getattr(self.canonicalizer, "config_label", ""),
            ),
            operating_plan_precommitted=bool(self.contract.require_precommitted_operating_plan),
        )
        left_canon, raw_idx, can_idx, ik_idx, blocks = self._index(left)
        self._answers = {}  # calibration query key -> confirmed left record, or None when nothing at or above the floor matched
        self._calibration_exhausted = False
        if self.contract.use_qualifier_blocking and ("*",) not in blocks and (none := sum(self._block_key(r) == ("*",) for r in right)):
            warnings.warn(f"{none} queries have no block value; unless an identity key resolves them they are compared with nothing and count as "
                          "outside the guarantee", stacklevel=2)
        trace.block_sizes = {str(k): len(v) for k, v in blocks.items()}
        right_canon = {r.key: self.canonicalizer.canonicalize(r.representation) for r in right}

        # Exact fast path.  If every execution query has a unique qualifier-compatible raw or
        # canonical identity, this batch is an exact join and does not require statistical AQP
        # calibration.  This prevents a finite-sample confidence bound from incorrectly marking
        # an already exact workload as contract-unmet.
        exact_preflight: list[tuple[JoinRecord, JoinRecord]] = []
        if self.contract.max_matches_per_query == 1:
            for r in right:
                l = self._unique_exact_match(r, right_canon[r.key], raw_idx, can_idx, ik_idx)
                if l is None:
                    exact_preflight = []
                    break
                exact_preflight.append((l, r))
        if right and self.contract.max_matches_per_query == 1 and len(exact_preflight) == len(right):
            trace.contract_met = True
            trace.certificate_status = "deterministic_exact"
            trace.share_exact, trace.share_residual_estimate, trace.share_outside_estimate = 1.0, 0.0, 0.0
            trace.bound_method = "deterministic_exact_identity"
            trace.selected_threshold = 1.0
            trace.policy_steps.append(PolicyStep(
                threshold=1.0, sampled_queries=len(right), successes=len(right),
                estimated_recall=1.0, recall_lower_bound=1.0, mean_candidates=1.0,
                action=AdaptiveJoinPolicy.STOP_EXACT,
            ))
            matches = []
            for l, r in exact_preflight:
                rc = right_canon[r.key]
                raw_method = self.canonicalizer.canonicalize(l.representation).raw == rc.raw
                matches.append(JoinMatch(l.key, r.key, 1.0, "raw_exact" if raw_method else "canonical_exact", 1.0, 1.0))
                if raw_method:
                    trace.exact_raw_matches += 1
                else:
                    trace.exact_canonical_matches += 1
                trace.candidate_pairs += 1
            trace.elapsed_s = time.perf_counter() - start
            return JoinResult(matches=matches, trace=trace)
        calibration_queries = calibration_right if calibration_right is not None else right
        calibration_canon = (
            right_canon
            if calibration_queries is right
            else {r.key: self.canonicalizer.canonicalize(r.representation) for r in calibration_queries}
        )
        trace.calibration_queries = len(calibration_queries) if calibrate else 0

        # The sample comes from the batch: finish the exact stage first, whatever fixes n, so that no pair is asked about twice.
        self._loose, self._target_n, self._residual = {}, self.contract.sample_size, None
        if (calibrate and oracle is not None and calibration_queries is right and self.contract.calibration_scope == "residual"
                and self.contract.verify_all_approximate and self.contract.max_execution_oracle_calls is None):
            self._residual = self._finish_exact_stage(right, right_canon, oracle, trace)
            if self.contract.sample_divisor and self.contract.sample_basis == "queries":
                self._target_n = calibration_size(
                    self._residual, divisor=self.contract.sample_divisor, minimum=self.contract.sample_size,
                    target=self.contract.target_recall, alpha=1 - self.contract.confidence)
        threshold = (
            self._calibrate_threshold(
                left, calibration_queries, left_canon, calibration_canon, blocks, oracle, trace
            )
            if calibrate
            else self.contract.thresholds[0]
        )
        if trace.policy_steps:
            trace.contract_met = trace.policy_steps[-1].recall_lower_bound >= self.contract.target_recall
            if trace.calibration_scope == "residual" and trace.calibration_residual_queries == 0:
                # v2 (D4): no residual calibration query exists; the contract is vacuous only if execution has
                # no residual query either (everything resolved by the exact-first chain).  Decided after execution.
                trace.contract_met = False
        trace.calibration_success = self.contract.calibration_success
        if not trace.verify_limit_steps:
            trace.selected_verify_limit = self.contract.effective_verify_limit
        approx_limit = trace.selected_verify_limit or None  # None slices keep every candidate
        trace.selected_threshold = threshold
        trace.coverage_floor = self.contract.effective_floor
        if calibrate and trace.policy_steps:
            # INS-v1 (REQ-7): at a threshold not above the floor, survival is 100% by definition and the bound only
            # restates the sample size.  Record it and do not call it a certificate.
            conditional = trace.calibration_scope == "residual" or self.contract.coverage_floor is not None
            trace.floor_selected = conditional and threshold <= trace.coverage_floor
            trace.certificate_status = "certified" if trace.contract_met else "refused"
            if trace.floor_selected and trace.contract_met:
                trace.contract_met = False
                trace.certificate_status = "vacuous_floor"
        # INS-v2 batch mode: calibration drew from the execution batch itself, so its labels answer those queries.
        batch_mode = calibrate and calibration_queries is right and trace.calibration_scope == "residual"
        # The guarantee covers the batch that was sampled. A certificate from a separate sample says nothing formal about
        # this batch unless both come from the same population, so the trace names its source.
        trace.certificate_scope = "batch" if batch_mode else "separate_sample" if calibrate else "none"
        if batch_mode and self._calibration_exhausted and self.contract.calibration_scan_cap is None and oracle is not None:
            trace.contract_met, trace.certificate_status = True, "exhaustive"
        # INS-v2: fail closed.  Without a certificate the operator withholds approximate matches; without an oracle a
        # verify-all contract cannot verify, so it withholds them too.  calibrate=False is an explicit uncertified run.
        can_verify = oracle is not None and self.contract.enable_execution_oracle
        refuse = self.contract.on_unmet == "refuse" and (
            (calibrate and not trace.contract_met) or (self.contract.verify_all_approximate and not can_verify))
        if refuse and calibrate and trace.certificate_status == "none":
            trace.certificate_status = "refused"
        matches: list[JoinMatch] = []

        for r in right:
            rc = right_canon[r.key]
            block_label = str(self._block_key(r))
            trace.block_query_counts[block_label] = trace.block_query_counts.get(block_label, 0) + 1
            # Raw equality is valuable for legacy identifiers / fixtures that are not valid SMILES.
            # In one-to-many mode, however, a single raw spelling must not mask additional
            # canonical-equivalent evidence rows.  Build the canonical-equivalent set first.
            raw_matches = [l for l in raw_idx.get(rc.raw, []) if self._compatible(self._q(l), self._q(r))]
            exact = []
            if rc.inchikey:
                exact.extend(ik_idx.get(rc.inchikey, []))
            if not exact and rc.canonical_smiles:
                exact.extend(can_idx.get(rc.canonical_smiles, []))
            exact = [l for l in exact if self._compatible(self._q(l), self._q(r))]
            seen_exact = set()
            exact = [l for l in exact if not (l.key in seen_exact or seen_exact.add(l.key))]

            if self.contract.max_matches_per_query > 1 and len(exact) > 1:
                # Identity-equivalent rows can still denote distinct assay/evidence records.
                # Verify them when an oracle is available and materialize up to K_m truths.
                selected_exact = []
                if oracle is not None and self.contract.enable_execution_oracle:
                    for l in exact[: self.contract.max_oracle_candidates]:
                        verdict = self._oracle_consensus(
                            oracle, l, r, trace, phase="execution", block_label=block_label
                        )
                        if verdict is None:
                            break
                        if verdict:
                            selected_exact.append(l)
                            if len(selected_exact) >= self.contract.max_matches_per_query:
                                break
                else:
                    selected_exact = exact[: self.contract.max_matches_per_query]
                if selected_exact:
                    trace.many_to_many_queries += 1
                    for l in selected_exact:
                        matches.append(JoinMatch(l.key, r.key, 1.0, "oracle_exact" if oracle is not None else "canonical_exact", 1.0, 1.0, oracle is not None))
                        trace.exact_canonical_matches += 1
                    trace.candidate_pairs += len(exact)
                    continue

            if len(raw_matches) == 1:
                l = raw_matches[0]
                matches.append(JoinMatch(l.key, r.key, 1.0, "raw_exact", 1.0, 1.0))
                trace.exact_raw_matches += 1
                trace.candidate_pairs += 1
                continue

            if len(exact) == 1:
                l = exact[0]
                matches.append(JoinMatch(l.key, r.key, 1.0, "canonical_exact", 1.0, 1.0))
                trace.exact_canonical_matches += 1
                trace.candidate_pairs += 1
                continue

            if batch_mode and r.key in self._answers:
                trace.calibration_answered_queries += 1
                hit = self._answers[r.key]
                if hit is None:
                    trace.unmatched += 1
                else:
                    trace.calibration_confirmed_matches += 1
                    matches.append(JoinMatch(hit[0].key, r.key, hit[1], "oracle_calibration", 1.0, hit[1], True))
                continue

            if self.contract.connectivity_tier != "off":
                acc, conn, verified = self._loose.get(r.key) or self._connectivity_resolve(r, rc, oracle, trace, "execution", block_label)
                if acc is not None:
                    matches.append(JoinMatch(acc.key, r.key, 1.0, "connectivity_verified" if verified else "connectivity_exact", 1.0, 1.0, verified))
                    trace.exact_connectivity_matches += 1
                    trace.candidate_pairs += len(conn)
                    continue
                if getattr(self, "_conn_budget_exhausted", False):
                    trace.unmatched += 1
                    continue

            block = self._block_candidates(r, blocks)
            trace.blocked_pairs += max(0, len(left) - len(block))
            if refuse:
                trace.refused_queries += 1
                trace.refused_exhaustive_call_bound += len(self._candidate_set(r, block, left_canon, rc, self.contract.effective_floor))
                trace.unmatched += 1
                continue
            cand = self._candidate_set(r, block, left_canon, rc, threshold)
            trace.candidate_pairs += len(cand)
            trace.block_candidate_counts[block_label] = trace.block_candidate_counts.get(block_label, 0) + len(cand)
            trace.block_candidate_count_samples.setdefault(block_label, []).append(len(cand))
            top_margin = (cand[0][1] - cand[1][1]) if len(cand) > 1 else (1.0 if cand else 0.0)
            trace.block_top_margin_samples.setdefault(block_label, []).append(float(top_margin))
            compatible_count = sum(
                1 for l in block
                if self._compatible(self._q(l), self._q(r))
            )
            trace.scored_pairs += compatible_count
            trace.execution_scored_pairs += compatible_count
            if not cand:
                trace.unmatched += 1
                continue

            trace.approximate_queries += 1
            if len(cand) == 1:
                trace.singleton_approximate_queries += 1

            verified = False
            selected = cand[0]
            selected_items = [selected]
            # Agentic escalation: only ambiguous top candidates are sent to the expensive oracle.
            ambiguous = len(cand) > 1 and (cand[0][1] - cand[1][1]) < self.contract.uncertain_margin
            should_verify = bool(self.contract.verify_all_approximate or ambiguous)
            if self.contract.verify_all_approximate:
                trace.verify_all_trigger_queries += 1
            if should_verify:
                trace.block_ambiguous_counts[block_label] = trace.block_ambiguous_counts.get(block_label, 0) + 1
            if oracle is not None and should_verify and self.contract.enable_execution_oracle:
                truths = []
                budget_exhausted = False
                for item in cand[:approx_limit]:
                    verdict = self._oracle_consensus(
                        oracle, item[0], r, trace, phase="execution", block_label=block_label
                    )
                    if verdict is None:
                        budget_exhausted = True
                        break
                    if verdict:
                        truths.append(item)
                        if len(truths) >= max(1, self.contract.max_matches_per_query):
                            break
                if truths:
                    selected_items = truths
                    verified = True
                    trace.verified_approximate_queries += 1
                else:
                    # Once the verification policy rejects candidates or cannot complete because
                    # the precommitted oracle budget is exhausted, fail closed rather than falling
                    # back to an unverified proxy match.
                    trace.oracle_rejected_queries += 1
                    trace.unmatched += 1
                    continue
            if (
                self.contract.require_verified_approximate_many_to_many
                and not verified
                and len(selected_items) > 1
            ):
                selected_items = selected_items[:1]
            if len(selected_items) > 1:
                trace.many_to_many_queries += 1
            for l, score, qscore, fpscore in selected_items:
                matches.append(
                    JoinMatch(
                        l.key, r.key, score, "oracle" if verified else "approximate",
                        qscore, fpscore, verified,
                    )
                )
                trace.approximate_matches += 1
                if not verified:
                    trace.unverified_approximate_matches += 1

        # A complete scan that found no partner stays "exhaustive": every residual query has its answer.
        if (trace.calibration_scope == "residual" and trace.calibration_residual_queries == 0 and trace.total_queries
                and trace.certificate_status != "exhaustive"):
            exact_n = trace.exact_raw_matches + trace.exact_canonical_matches + trace.exact_connectivity_matches
            trace.contract_vacuous = exact_n == trace.total_queries
            trace.contract_met = trace.contract_vacuous
            if trace.contract_vacuous:
                trace.certificate_status = "vacuous_no_residual"
        # v2: label-free mixture bound.  Exact-identity resolutions are observed at execution time without labels.
        # pi + (1 - pi) * LB_residual bounds overall coverage only when no execution query falls outside the
        # guarantee (no partner in the block, or partner below the floor); see the three shares below.
        if trace.total_queries:
            pi = (trace.exact_raw_matches + trace.exact_canonical_matches + trace.exact_connectivity_matches) / trace.total_queries
            trace.execution_exact_fraction = pi
            trace.share_exact = pi
            seen = trace.calibration_residual_queries + trace.calibration_no_truth
            if trace.calibration_scope == "residual" and seen:
                # Split of the non-exact share estimated from the calibration sample.  Unmatched queries and missed
                # partners cannot be told apart without truth labels, so the outside share is not a loss rate.
                trace.share_outside_estimate = (1.0 - pi) * trace.calibration_no_truth / seen
                trace.share_residual_estimate = (1.0 - pi) - trace.share_outside_estimate
            steps = [st for st in trace.policy_steps if st.action != "SAMPLE"]
            if steps and trace.calibration_scope == "residual":
                trace.mixture_lower_bound = pi + (1.0 - pi) * steps[-1].recall_lower_bound
        trace.elapsed_s = time.perf_counter() - start
        return JoinResult(matches=matches, trace=trace)
