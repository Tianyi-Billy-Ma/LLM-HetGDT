"""Twitter-HetDrug schema (paper App. B, Tables 5 and 6) as an in-memory graph.

Every loader (synthetic or private) returns a `HetGraph`; nothing downstream
knows where the data came from.
"""

from dataclasses import dataclass

import torch

TARGET = "user"
NODE_TYPES = ("user", "tweet", "keyword")
# R1-R6 (App. B "Relations"). Edge tensors are [2, E]: row 0 indexes the source
# type, row 1 the destination type.
RELATIONS = (
    ("user", "follow", "user"),  # R1
    ("user", "post", "tweet"),  # R2
    ("user", "engage", "tweet"),  # R3
    ("user", "profile", "keyword"),  # R4
    ("tweet", "include", "keyword"),  # R5
    ("tweet", "tag", "keyword"),  # R6
)
BENIGN, PARTICIPANT = 0, 1  # binary labels; participant is the minority class


@dataclass
class HetGraph:
    x: dict[str, torch.Tensor]  # node type -> float [N_type, d_type] (SentenceBert)
    edges: dict[tuple[str, str, str], torch.Tensor]  # relation -> long [2, E]
    y: torch.Tensor  # long [N_user], BENIGN / PARTICIPANT
    # Optional raw text per node, only needed for LLM augmentation (Sec. 3.2.1).
    # User text is "Username: ...; User ID: ...; User Profile: ...".
    text: dict[str, list[str]] | None = None

    def num(self, node_type: str) -> int:
        return self.x[node_type].shape[0]

    def validate(self) -> "HetGraph":
        assert set(self.x) == set(NODE_TYPES), f"node types {set(self.x)}"
        for rel, e in self.edges.items():
            src, _, dst = rel
            assert e.dtype == torch.long and e.dim() == 2 and e.shape[0] == 2, rel
            if e.numel():
                assert e[0].max() < self.num(src) and e[1].max() < self.num(dst), rel
                assert e.min() >= 0, rel
        assert self.y.shape == (self.num(TARGET),)
        assert set(self.y.unique().tolist()) <= {BENIGN, PARTICIPANT}
        if self.text is not None:
            for t, texts in self.text.items():
                assert len(texts) == self.num(t), t
        return self
