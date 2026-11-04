"""Dependency-light hyper-relational retriever for AHR-joined HxBioKG.

Unlike the StarE retriever, this path needs no torch_geometric checkpoint and is therefore suitable
for deterministic artifact evaluation.  It preserves qualifiers/provenance and orders evidence by
join confidence plus local graph distance.  A learned StarE/FastStarE retriever remains an optional
ablation rather than a hidden dependency of the AHR-Join result.
"""
from __future__ import annotations

from dataclasses import dataclass

from txagentrag.kg.hxbiokg import HxBioKG, HyperRelFact


@dataclass
class HyperRelContext:
    facts: list[HyperRelFact]
    serialized: str
    scores: list[float]


class HyperRelationalContextRetriever:
    def __init__(self, kg: HxBioKG) -> None:
        self.kg = kg
        self._adj: dict[str, list[int]] = {}
        for i, fact in enumerate(kg.facts):
            self._adj.setdefault(fact.subject, []).append(i)
            self._adj.setdefault(fact.object, []).append(i)

    @staticmethod
    def _fact_score(fact: HyperRelFact, hop: int) -> float:
        provenance = 0.05 if fact.qualifiers.get("source") else 0.0
        try:
            jc = float(fact.qualifiers.get("join_confidence", 0.0))
        except (TypeError, ValueError):
            jc = 0.0
        return (1.0 / max(1, hop)) + provenance + 0.25 * jc

    def retrieve(
        self,
        anchor_names: list[str],
        *,
        k_hop: int = 2,
        top_n: int = 12,
        max_sameas_per_source_record: int | None = 2,
    ) -> HyperRelContext:
        frontier = {a for a in anchor_names if a in self._adj}
        visited = set(frontier)
        candidates: dict[int, tuple[float, int]] = {}
        for hop in range(1, max(1, k_hop) + 1):
            nxt: set[str] = set()
            for ent in sorted(frontier):
                for fid in self._adj.get(ent, []):
                    fact = self.kg.facts[fid]
                    score = self._fact_score(fact, hop)
                    old = candidates.get(fid)
                    if old is None or score > old[0]:
                        candidates[fid] = (score, hop)
                    for nb in (fact.subject, fact.object):
                        if nb not in visited:
                            visited.add(nb)
                            nxt.add(nb)
            frontier = nxt
            if not frontier:
                break
        ranked_all = sorted(candidates.items(), key=lambda kv: (-kv[1][0], kv[0]))
        ranked = []
        sameas_counts: dict[str, int] = {}
        for fid, meta in ranked_all:
            fact = self.kg.facts[fid]
            if fact.relation == "sameAs" and max_sameas_per_source_record is not None:
                group = str(fact.qualifiers.get("join_right_record") or fact.object)
                count = sameas_counts.get(group, 0)
                if count >= max(1, int(max_sameas_per_source_record)):
                    continue
                sameas_counts[group] = count + 1
            ranked.append((fid, meta))
            if len(ranked) >= top_n:
                break
        facts = [self.kg.facts[fid] for fid, _ in ranked]
        scores = [meta[0] for _, meta in ranked]
        return HyperRelContext(facts, self._serialize(facts), scores)

    @staticmethod
    def _serialize(facts: list[HyperRelFact]) -> str:
        if not facts:
            return "(no related HRKG facts)"
        lines = []
        for fact in facts:
            quals = ", ".join(f"{k}={v}" for k, v in sorted(fact.qualifiers.items()))
            suffix = f" | {quals}" if quals else ""
            lines.append(f"({fact.subject}) -[{fact.relation}]-> ({fact.object}){suffix}")
        return "\n".join(lines)
