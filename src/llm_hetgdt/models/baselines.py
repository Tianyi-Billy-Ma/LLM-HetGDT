"""Cheap baselines from Table 10 that reuse this code: GCN (G1) on the meta-path
graphs, HeCo (G3) + MLP classifier, and the G4 imbalance fixes
(Re-weighting, Over-sampling, SMOTE) on top of the HeCo embeddings.
"""

import torch
import torch.nn.functional as F
from torch import nn

from llm_hetgdt.models.layers import MLP, gcn_aggregate


class GCN(nn.Module):
    """Two GCN layers over the union of meta-path graphs with target features
    (App. E: homogeneous baselines use all meta-paths), then a 2-layer MLP."""

    def __init__(self, in_dim: int, dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.l1, self.l2 = nn.Linear(in_dim, dim), nn.Linear(dim, dim)
        self.drop = dropout
        self.head = MLP(dim, num_classes, 2, dropout, "none")

    def forward(self, x: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        # A_norm X W + b: propagate, then the linear layer, so the bias is added
        # after aggregation as in Kipf & Welling's GCN (W commutes with A_norm).
        h = F.relu(self.l1(gcn_aggregate(x, edges, n)))
        h = F.dropout(h, self.drop, self.training)
        h = F.relu(self.l2(gcn_aggregate(h, edges, n)))
        return self.head(F.dropout(h, self.drop, self.training))


def class_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Re-weighting: inverse class frequency, normalised to mean 1 (assumption A11)."""
    w = 1.0 / torch.bincount(y, minlength=num_classes).clamp(min=1).float()
    return w * num_classes / w.sum()


def oversample(z: torch.Tensor, y: torch.Tensor, gen: torch.Generator):
    """Duplicate minority rows until every class matches the majority."""
    counts = torch.bincount(y)
    zs, ys = [z], [y]
    for c, n in enumerate(counts.tolist()):
        if 0 < n < counts.max():
            idx = (y == c).nonzero().flatten()
            pick = idx[torch.randint(len(idx), (int(counts.max()) - n,), generator=gen)]
            zs.append(z[pick])
            ys.append(y[pick])
    return torch.cat(zs), torch.cat(ys)


def smote(z: torch.Tensor, y: torch.Tensor, gen: torch.Generator, k: int = 5):
    """SMOTE (Chawla et al. 2002): interpolate a minority row toward one of its
    k nearest same-class neighbours until classes are balanced."""
    counts = torch.bincount(y)
    zs, ys = [z], [y]
    for c, n in enumerate(counts.tolist()):
        need = int(counts.max()) - n
        if n == 0 or need <= 0:
            continue
        if n == 1:
            raise ValueError(f"SMOTE needs >= 2 training samples of class {c}, got 1")
        zc = z[y == c]
        d = torch.cdist(zc, zc).fill_diagonal_(float("inf"))
        nn_idx = d.topk(min(k, n - 1), largest=False).indices
        base = torch.randint(n, (need,), generator=gen)
        nbr = nn_idx[base, torch.randint(nn_idx.shape[1], (need,), generator=gen)]
        lam = torch.rand(need, 1, generator=gen)
        zs.append(zc[base] + lam * (zc[nbr] - zc[base]))
        ys.append(torch.full((need,), c, dtype=torch.long))
    return torch.cat(zs), torch.cat(ys)
