from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util


@dataclass(frozen=True)
class ExternalBaseline:
    name: str
    task_semantics: str
    official_artifact: str
    applicability: str
    installed_here: bool
    executed_in_frozen_artifact: bool = False
    reason_not_executed: str = ""


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def semantic_join_baseline_registry() -> list[dict]:
    """Auditable registry separating official systems from local reproducible controls.

    The frozen artifact records whether an official framework is importable in the executing
    environment.  It never relabels the local supervised-ER or TF-IDF controls as an official
    Splink/Dedupe/LOTUS/SemBench reproduction.
    """
    rows = [
        ExternalBaseline(
            "Splink",
            "Fellegi-Sunter probabilistic record linkage with blocking and EM-style estimation",
            "https://github.com/moj-analytical-services/splink",
            "strong structured-ER framework; chemistry fields require an adapted comparison setup",
            _installed("splink"),
            False,
            "not vendored; package/network availability is intentionally external to the frozen artifact",
        ),
        ExternalBaseline(
            "Dedupe",
            "active-learning / learned record linkage and entity resolution",
            "https://github.com/dedupeio/dedupe",
            "strong learned ER framework; requires labeled training pairs and adapted chemistry comparators",
            _installed("dedupe"),
            False,
            "not vendored; package/network availability is intentionally external to the frozen artifact",
        ),
        ExternalBaseline(
            "LOTUS",
            "LLM semantic operators including joins with accuracy/cost optimization",
            "https://github.com/stanford-futuredata/lotus",
            "architectural semantic-operator comparator; requires its LLM/embedding stack and NL predicate",
            _installed("lotus"),
            False,
            "official environment/model dependencies are not vendored in the frozen artifact",
        ),
        ExternalBaseline(
            "SemBench",
            "benchmark harness for semantic data-processing engines and query operators",
            "https://sembench.org/",
            "benchmark context rather than a chemistry-native correspondence engine",
            False,
            False,
            "the artifact provides a SemBench-style local control; it does not claim an official SemBench run",
        ),
        ExternalBaseline(
            "FDJ",
            "featurized-decomposition semantic join with statistical guarantees",
            "paper artifact / authors' maintained implementation when available",
            "statistical semantic-join comparator; predicate semantics differ from chemical identity",
            False,
            False,
            "official implementation is not vendored in the frozen artifact",
        ),
        ExternalBaseline(
            "SemJoin",
            "agent-routed cluster/classifier semantic join",
            "authors' implementation when available",
            "strategy-routing comparator; requires LLM advisor/embedding or classifier backend",
            False,
            False,
            "official implementation is not vendored in the frozen artifact",
        ),
        ExternalBaseline(
            "MosaicJoin",
            "compact semantic sketches for value-level join discovery",
            "authors' implementation when available",
            "join-discovery comparator rather than correspondence materialization under scientific qualifiers",
            False,
            False,
            "official implementation is not vendored in the frozen artifact",
        ),
    ]
    return [asdict(x) for x in rows]
