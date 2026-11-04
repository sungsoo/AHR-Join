"""HxBioKG data structures: an in-memory representation of qualified hyper-relational facts.

Bioactivity facts are stored as ``HyperRelFact`` (s, r, o plus qualifiers); entities and relations are
mapped to canonical indices and converted to PyTorch Geometric ``Data``. No external graph database
server is needed; the representation is plain tensors in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
try:
    from torch_geometric.data import Data
except Exception:  # optional for join-only / lightweight CPU environments
    class Data:  # minimal attribute container; StarE still requires torch_geometric separately
        pass


@dataclass(frozen=True)
class HyperRelFact:
    """A hyper-relational fact with qualifiers.

    Example: subject="CHEMBL25" (compound), relation="hasActivity",
        object="P00533"(target), qualifiers={"assay":"B", "value_nm":"15"}
    """

    subject: str
    relation: str
    object: str
    qualifiers: dict[str, str] = field(default_factory=dict)


class HxBioKG:
    """In-memory hyper-relational bioactivity knowledge graph.

    Entities (compounds, targets, structures), relations, and qualifiers get canonical indices,
    and the graph serializes to a PyG ``Data`` object that a StarE-style encoder can consume.
    """

    def __init__(self) -> None:
        self.facts: list[HyperRelFact] = []
        self._ent2id: dict[str, int] = {}
        self._rel2id: dict[str, int] = {}

    # ---- build ----
    def _ent_id(self, name: str) -> int:
        return self._ent2id.setdefault(name, len(self._ent2id))

    def _rel_id(self, name: str) -> int:
        return self._rel2id.setdefault(name, len(self._rel2id))

    def add_fact(self, fact: HyperRelFact) -> None:
        """Register a fact and index its entities, relation, and qualifiers."""
        self._ent_id(fact.subject)
        self._ent_id(fact.object)
        self._rel_id(fact.relation)
        for qr, qv in fact.qualifiers.items():
            self._rel_id(f"qual:{qr}")
            self._ent_id(f"qval:{qv}")  # qualifier values (including literals) are embedded in the entity space
        self.facts.append(fact)

    @property
    def num_entities(self) -> int:
        return max(len(self._ent2id), 1)

    @property
    def num_relations(self) -> int:
        return max(len(self._rel2id), 1)

    def entity_id(self, name: str) -> int | None:
        return self._ent2id.get(name)

    # ---- PyG conversion ----
    def to_pyg(self) -> Data:
        """Hyper-relational facts -> PyG ``Data`` (edges plus qualifier tensors).

        Qualifiers are flattened into separate tensors (qual_rel, qual_val, qual_index)
        so that a StarE convolution can aggregate them per edge.
        """
        src, dst, etype = [], [], []
        q_rel, q_val, q_idx = [], [], []
        for e, f in enumerate(self.facts):
            src.append(self._ent2id[f.subject])
            dst.append(self._ent2id[f.object])
            etype.append(self._rel2id[f.relation])
            for qr, qv in f.qualifiers.items():
                q_rel.append(self._rel2id[f"qual:{qr}"])
                q_val.append(self._ent2id[f"qval:{qv}"])
                q_idx.append(e)

        data = Data()
        data.num_nodes = self.num_entities
        data.edge_index = torch.tensor([src, dst], dtype=torch.long) if src else torch.empty(2, 0, dtype=torch.long)
        data.edge_type = torch.tensor(etype, dtype=torch.long) if etype else torch.empty(0, dtype=torch.long)
        # qualifier tensors hold ids because the encoder uses them as embedding lookups
        data.qual_rel_id = torch.tensor(q_rel, dtype=torch.long) if q_rel else torch.empty(0, dtype=torch.long)
        data.qual_val_id = torch.tensor(q_val, dtype=torch.long) if q_val else torch.empty(0, dtype=torch.long)
        data.qual_index = torch.tensor(q_idx, dtype=torch.long) if q_idx else torch.empty(0, dtype=torch.long)
        return data
