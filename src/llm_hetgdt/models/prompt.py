"""HG prompting function and prompt tuning (Sec. 3.2.2-3.2.3).

Node prompt (Eqs. 5-7), structure prompt (Eqs. 8-9), drug trafficking prompt
(class prototypes C, Eq. 10), Z' = Z + delta * S, and
L_pt = L_ce + lambda * ||C C^T - I||_F^2 (Eqs. 11-12). The pre-trained encoder
is frozen (App. Alg. 1); gradients still flow through it into the node prompt.
"""

import torch
import torch.nn.functional as F
from torch import nn

from llm_hetgdt.data.schema import TARGET
from llm_hetgdt.data.views import Views
from llm_hetgdt.models.heco import HeCo
from llm_hetgdt.models.layers import MLP, PMA, SemanticAttention, att


class LLMHetGDT(nn.Module):
    def __init__(
        self,
        encoder: HeCo,
        in_dims: dict[str, int],
        dim: int,
        num_classes: int,
        num_metapaths: int,
        cfg: dict,
    ):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.cfg = cfg
        k, heads, layers, drop = cfg["num_tokens"], cfg["heads"], cfg["layers"], cfg["dropout"]
        d_t = in_dims[TARGET]
        if cfg["node_prompt"]:
            # F^C in R^{K x d_T} per class, and F^A in R^{K x d_A} per other type.
            # F^A only exists with schema_view: under Z = z^mp (Sec. 3.1) no
            # non-target feature reaches Z, so Eq. 7 would be dead (A20).
            self.class_tokens = nn.Parameter(torch.empty(num_classes, k, d_t).uniform_(-1, 1))
            self.type_tokens = nn.ParameterDict({
                t: nn.Parameter(torch.empty(k, d).uniform_(-1, 1))
                for t, d in in_dims.items() if t != TARGET and cfg["schema_view"]
            })
            self.node_pma = PMA(d_t, heads, layers, drop)
        if cfg["structure_prompt"]:
            self.struct_pma = nn.ModuleList(PMA(dim, heads, layers, drop) for _ in range(num_metapaths))
            self.struct_sem = SemanticAttention(dim)
        # "we employ an MLP to project them into sample embedding space" (Sec. 3.2.3);
        # one MLP shared by Z, S and C (assumption A5).
        self.proj = MLP(dim, dim, layers, drop, cfg["norm"])
        if cfg["class_prompt"]:
            self.prototypes = nn.Parameter(torch.zeros(num_classes, dim))
        else:  # ablation A2: plain linear classifier instead of prototypes
            self.classifier = nn.Linear(dim, num_classes)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # frozen: no dropout either
        return self

    @torch.no_grad()
    def init_prototypes(self, x, views: Views, idx: torch.Tensor, y: torch.Tensor):
        """Eq. 10: each prototype = mean pre-trained embedding of its labelled nodes."""
        if self.cfg["class_prompt"]:
            z = self.encoder.embed(x, views, self.cfg["schema_view"])[idx]
            for c in range(len(self.prototypes)):
                self.prototypes[c] = z[y == c].mean(0)

    def prompt_features(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if not self.cfg["node_prompt"]:
            return x
        xt = x[TARGET]
        n, c = xt.shape[0], self.class_tokens.shape[0]
        f_bar = torch.stack([att(xt, f) for f in self.class_tokens], 1)  # Eq. 5 [N, C, d_T]
        index = torch.arange(n).repeat_interleave(c)
        out = {TARGET: xt + self.node_pma(f_bar.reshape(n * c, -1), index, n)}  # Eq. 6
        for t, f in self.type_tokens.items():
            out[t] = x[t] + att(x[t], f)  # Eq. 7
        return out

    def embed(self, x, views: Views) -> torch.Tensor:
        z = self.encoder.embed(self.prompt_features(x), views, self.cfg["schema_view"])
        out = self.proj(z)
        if self.cfg["structure_prompt"]:
            n = z.shape[0]
            hs = [pma(z[e[0]], e[1], n) for pma, e in zip(self.struct_pma, views.metapaths)]  # Eq. 8
            s = self.struct_sem(hs)  # Eq. 9
            out = out + self.cfg["delta"] * self.proj(s)  # Z' = Z + delta S
        return out

    def logits(self, z: torch.Tensor) -> torch.Tensor:
        if not self.cfg["class_prompt"]:
            return self.classifier(z)
        c = self.proj(self.prototypes)
        return F.normalize(z, dim=-1) @ F.normalize(c, dim=-1).T / self.cfg["tau"]

    def loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # L_ce: Eq. 1 against the class prototypes == softmax CE over cos/tau.
        loss = F.cross_entropy(logits, y)
        if self.cfg["class_prompt"]:
            c = self.prototypes
            eye = torch.eye(len(c))
            loss = loss + self.cfg["lambda"] * ((c @ c.T - eye) ** 2).sum()  # L_o
        return loss
