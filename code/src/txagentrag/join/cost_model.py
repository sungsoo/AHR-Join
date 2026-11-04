from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PlanObservation:
    """One local physical-plan micro-observation.

    Counts are deliberately engine-facing rather than chemistry-specific so the same interface can
    be populated by a columnar DBMS operator later.
    """

    scored_pairs: int
    oracle_calls: int
    queries: int
    elapsed_s: float
    plan: str = "bulk_proxy"


@dataclass(frozen=True)
class CostPrediction:
    elapsed_s: float
    coefficients: tuple[float, ...]
    feature_order: tuple[str, ...]


class LinearPhysicalCostModel:
    """Tiny local least-squares cost model over observable operator statistics.

    This is not claimed as a globally learned optimizer. It is an explicit extension point that
    turns v6's statistics surface into a fit/predict interface and can be replaced by a DBMS-native
    model without changing AHR-Join's semantic contract.
    """

    feature_order = ("intercept", "scored_pairs", "oracle_calls", "queries")

    def __init__(self) -> None:
        self.coefficients: tuple[float, ...] | None = None

    @staticmethod
    def _x(obs: PlanObservation) -> list[float]:
        return [1.0, float(obs.scored_pairs), float(obs.oracle_calls), float(obs.queries)]

    def fit(self, observations: list[PlanObservation]) -> "LinearPhysicalCostModel":
        if len(observations) < 4:
            raise ValueError("at least four observations are required to fit four coefficients")
        try:
            import numpy as np
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("numpy is required for LinearPhysicalCostModel.fit") from exc
        x = np.asarray([self._x(o) for o in observations], dtype=float)
        y = np.asarray([max(0.0, float(o.elapsed_s)) for o in observations], dtype=float)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        self.coefficients = tuple(float(v) for v in coef)
        return self

    def predict(self, *, scored_pairs: int, oracle_calls: int = 0, queries: int = 1) -> CostPrediction:
        if self.coefficients is None:
            raise RuntimeError("fit must be called before predict")
        x = [1.0, float(scored_pairs), float(oracle_calls), float(queries)]
        pred = max(0.0, sum(a * b for a, b in zip(self.coefficients, x)))
        return CostPrediction(pred, self.coefficients, self.feature_order)

    def r2(self, observations: list[PlanObservation]) -> float:
        if self.coefficients is None or not observations:
            return 0.0
        ys = [float(o.elapsed_s) for o in observations]
        preds = [
            self.predict(
                scored_pairs=o.scored_pairs,
                oracle_calls=o.oracle_calls,
                queries=o.queries,
            ).elapsed_s
            for o in observations
        ]
        mean_y = sum(ys) / len(ys)
        ss_tot = sum((y - mean_y) ** 2 for y in ys)
        ss_res = sum((y - p) ** 2 for y, p in zip(ys, preds))
        return 1.0 if ss_tot <= 1e-18 and ss_res <= 1e-18 else (0.0 if ss_tot <= 1e-18 else 1.0 - ss_res / ss_tot)
