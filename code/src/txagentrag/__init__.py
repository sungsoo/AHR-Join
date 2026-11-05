"""txagentrag: the research package behind AHR-Join.

Modules used by the AHR-Join paper artifact:
- join: the AHR-Join operator (identity chain with a verified connectivity tier, qualifier blocking,
        residual-scope fixed-sequence calibration, verification modes, cost model, SQLite prototype)
- kg:   HxBioKG, an in-memory hyper-relational fact store with qualifiers
- rag:  a bounded hyper-relational retriever over HxBioKG
The full TxAgentRAG system (adapters, LLM providers, reflexive controller) is not part of the public artifact.
"""

__version__ = "17.0.0"
