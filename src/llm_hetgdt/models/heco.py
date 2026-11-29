"""Pre-train HGNN (Sec. 3.1): HeCo-style cross-view encoder (Wang et al. 2021)
with the temperature-scaled contrastive loss of Eq. 1.
"""

import torch
import torch.nn.functional as F
from torch import nn

from llm_hetgdt.data.schema import TARGET
from llm_hetgdt.data.views import Views
from llm_hetgdt.models.layers import SemanticAttention, gcn_aggregate, segment_softmax


class SchemaAttention(nn.Module):
    """HeCo intra-type attention: target i attends over its type-A neighbours."""

    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.a = nn.Parameter(torch.empty(1, 2 * dim))
        nn.init.xavier_normal_(self.a, gain=1.414)
        self.drop = nn.Dropout(dropout)

    def forward(self, h_nbr, h_tgt, edges):
        a = self.drop(self.a)
        d = h_tgt.shape[1]
        s = F.leaky_relu(h_tgt[edges[1]] @ a[0, :d] + h_nbr[edges[0]] @ a[0, d:])
        alpha = segment_softmax(s[:, None], edges[1], h_tgt.shape[0])
        out = torch.zeros_like(h_tgt).index_add(0, edges[1], alpha * h_nbr[edges[0]])
        return F.elu(out)


class HeCo(nn.Module):
    def __init__(
        self,
        in_dims: dict[str, int],
        dim: int,
        num_metapaths: int,
        schema_types: list[str],
        tau: float,
        feat_drop: float,
        attn_drop: float,
    ):
        super().__init__()
        self.tau = tau
        # Type-specific mapping X^A W^A + b^A (Sec. 3.1).
        self.proj = nn.ModuleDict({t: nn.Linear(d, dim) for t, d in in_dims.items()})
        self.feat_drop = nn.Dropout(feat_drop)
        self.mp_lin = nn.ModuleList(nn.Linear(dim, dim, bias=False) for _ in range(num_metapaths))
        self.mp_act = nn.ModuleList(nn.PReLU() for _ in range(num_metapaths))
        self.mp_sem = SemanticAttention(dim, attn_drop)
        self.sc_att = nn.ModuleDict({t: SchemaAttention(dim, attn_drop) for t in schema_types})
        self.sc_sem = SemanticAttention(dim, attn_drop)
        self.head = nn.Sequential(nn.Linear(dim, dim), nn.ELU(), nn.Linear(dim, dim))
        for m in [*self.proj.values(), *self.head]:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight, gain=1.414)

    def _project(self, x):
        return {t: F.elu(self.feat_drop(self.proj[t](v))) for t, v in x.items()}

    def _mp(self, h_tgt, views: Views):
        n = h_tgt.shape[0]
        zs = [
            act(gcn_aggregate(lin(h_tgt), e, n))
            for lin, act, e in zip(self.mp_lin, self.mp_act, views.metapaths)
        ]
        return self.mp_sem(zs)

    def _sc(self, h, views: Views):
        return self.sc_sem([self.sc_att[t](h[t], h[TARGET], e) for t, e in views.schema.items()])

    def embed(self, x: dict[str, torch.Tensor], views: Views, schema_view: bool = False):
        """Z = z^mp (Sec. 3.1), the meta-path view embedding of target nodes.
        schema_view=True returns z^mp + z^sc instead, so non-target features
        (and their Eq. 7 prompts) reach Z (assumption A20)."""
        h = self._project(x)
        z = self._mp(h[TARGET], views)
        return z + self._sc(h, views) if schema_view else z

    def loss(self, x, views: Views, batch: torch.Tensor) -> torch.Tensor:
        h = self._project(x)
        z_mp, z_sc = self._mp(h[TARGET], views), self._sc(h, views)
        return contrastive_loss(self.head(z_mp[batch]), self.head(z_sc[batch]), self.tau)


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, tau: float) -> torch.Tensor:
    """Eq. 1 with delta_ij = cos(z1_i, z2_j); positive pair is (i, i). The log is
    added (assumption A1): Eq. 1 as printed omits it."""
    sim = F.normalize(z1, dim=-1) @ F.normalize(z2, dim=-1).T / tau
    return F.cross_entropy(sim, torch.arange(len(z1)))
