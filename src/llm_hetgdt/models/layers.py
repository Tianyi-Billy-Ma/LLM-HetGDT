"""Building blocks from App. D: Att (Eq. 13), PMA set transformer (Eqs. 14-17),
semantic attention (Eqs. 18-20). Sets are given in segment form: values
[E, D] plus `index` [E] saying which set each value belongs to.
"""

import torch
import torch.nn.functional as F
from torch import nn


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax of scores [E, H] within each segment of `index`."""
    idx = index[:, None].expand_as(scores)
    mx = torch.full((n, scores.shape[1]), float("-inf"), dtype=scores.dtype)
    mx = mx.scatter_reduce(0, idx, scores, "amax", include_self=True)
    ex = (scores - mx[index]).exp()
    den = torch.zeros(n, scores.shape[1], dtype=scores.dtype).index_add(0, index, ex)
    return ex / den[index].clamp(min=1e-16)


def gcn_aggregate(x: torch.Tensor, edges: torch.Tensor, n: int) -> torch.Tensor:
    """GCN propagation D^-1/2 (A + I) D^-1/2 x (Kipf & Welling 2017), as used by
    HeCo's meta-path encoder and the GCN baseline. `edges` [2, E] must already be
    symmetric and contain self loops (`views.sample_metapath` guarantees both)."""
    deg = torch.bincount(edges[1], minlength=n).float().clamp(min=1)
    w = (deg[edges[0]] * deg[edges[1]]).rsqrt()[:, None]
    return torch.zeros(n, x.shape[1], dtype=x.dtype).index_add(0, edges[1], w * x[edges[0]])


class MLP(nn.Sequential):
    def __init__(self, dim: int, out: int, layers: int, dropout: float, norm: str):
        mods = []
        for _ in range(layers - 1):
            mods += [nn.Linear(dim, dim)]
            if norm == "layer":
                mods += [nn.LayerNorm(dim)]
            elif norm == "batch":
                mods += [nn.BatchNorm1d(dim)]
            mods += [nn.ReLU(), nn.Dropout(dropout)]
        super().__init__(*mods, nn.Linear(dim, out))


def att(x: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    """Eq. 13: per row of x [N, d], a softmax(sigma(f_k . x))-weighted sum of the
    K tokens [K, d]. sigma = LeakyReLU (assumption A4, from the original code)."""
    return torch.softmax(F.leaky_relu(x @ tokens.T), dim=-1) @ tokens


class PMA(nn.Module):
    """Eqs. 14-17: Q = LN(psi + MH(psi, Y, Y)); PMA = LN(Q + MLP(Q)), one
    learnable seed psi pooled over each set."""

    def __init__(self, dim: int, heads: int, layers: int, dropout: float):
        super().__init__()
        assert dim % heads == 0, (dim, heads)
        self.heads = heads
        self.seed = nn.Parameter(torch.empty(1, dim))
        nn.init.xavier_uniform_(self.seed)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.ln0, self.ln1 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = MLP(dim, dim, layers, dropout, "layer")

    def forward(self, y: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
        h, d = self.heads, y.shape[1]
        k = self.k(y).view(-1, h, d // h)
        v = self.v(y).view(-1, h, d // h)
        q = self.seed.view(1, h, d // h)
        a = segment_softmax((k * q).sum(-1), index, n)  # Eq. 16, no 1/sqrt(d) scaling
        mh = torch.zeros(n, h, d // h, dtype=y.dtype).index_add(0, index, a[..., None] * v)
        q_out = self.ln0(self.seed + mh.view(n, d))
        return self.ln1(q_out + self.mlp(q_out))


class SemanticAttention(nn.Module):
    """Eqs. 18-20 (HAN): w_P = mean_i q^T tanh(W H^P_i + b); beta = softmax(w)."""

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(dim, dim)
        self.q = nn.Parameter(torch.empty(1, dim))
        nn.init.xavier_normal_(self.fc.weight, gain=1.414)
        nn.init.xavier_normal_(self.q, gain=1.414)
        self.drop = nn.Dropout(dropout)

    def forward(self, hs: list[torch.Tensor]) -> torch.Tensor:
        w = torch.stack([(torch.tanh(self.fc(h)).mean(0) * self.drop(self.q)).sum() for h in hs])
        beta = torch.softmax(w, 0)
        return sum(b * h for b, h in zip(beta, hs))
