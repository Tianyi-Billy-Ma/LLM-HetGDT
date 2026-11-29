"""Graph views the encoder consumes: meta-path neighbours (App. D.3) and
network-schema neighbours of the target type (HeCo, Wang et al. 2021), plus
the stratified splits of Sec. 4.3.
"""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from llm_hetgdt.data.schema import TARGET, HetGraph


@dataclass
class Views:
    # One [2, E] edge list per meta-path over target nodes: row 0 = neighbour
    # (message source), row 1 = centre node. Symmetric, with self loops.
    metapaths: list[torch.Tensor]
    # Network schema (HeCo): non-target neighbour type -> [2, E], row 0 indexes
    # the neighbour type, row 1 the target node.
    schema: dict[str, torch.Tensor]


def type_edges(graph: HetGraph, a: str, b: str) -> torch.Tensor:
    """All a->b edges, union over relations, either stored direction."""
    parts = []
    for (s, _, d), e in graph.edges.items():
        if (s, d) == (a, b):
            parts.append(e)
        if (s, d) == (b, a):
            parts.append(e.flip(0))
    if not parts:
        return torch.empty(2, 0, dtype=torch.long)
    return torch.unique(torch.cat(parts, 1), dim=1)


def _csr(e: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.argsort(e[0], stable=True)
    rowptr = torch.zeros(n + 1, dtype=torch.long)
    rowptr[1:] = torch.bincount(e[0], minlength=n).cumsum(0)
    return rowptr, e[1, order]


def sample_metapath(
    graph: HetGraph, path: list[str], num_samples: int, gen: torch.Generator
) -> torch.Tensor:
    """Neighbours of each start node along `path` (e.g. user-tweet-user) by
    `num_samples` uniform random walks per node, deduplicated, made symmetric
    (meta-path relations like UTU are symmetric) and with self loops (A3)."""
    n = graph.num(path[0])
    start = torch.arange(n).repeat(num_samples)
    cur, alive = start.clone(), torch.ones(len(start), dtype=torch.bool)
    for a, b in pairwise(path):
        rowptr, col = _csr(type_edges(graph, a, b), graph.num(a))
        deg = rowptr[cur + 1] - rowptr[cur]
        alive &= deg > 0
        if not alive.any():
            break
        off = (torch.rand(len(cur), generator=gen) * deg.clamp(min=1)).long()
        cur = torch.where(alive, col[(rowptr[cur] + off).clamp(max=len(col) - 1)], 0)
    loops = torch.arange(n)
    src, dst = cur[alive], start[alive]
    e = torch.stack([torch.cat([src, dst, loops]), torch.cat([dst, src, loops])])
    return torch.unique(e, dim=1)


def build_views(
    graph: HetGraph, metapaths: list[str], num_samples: int, seed: int
) -> Views:
    gen = torch.Generator().manual_seed(seed)
    mps = [sample_metapath(graph, p.split("-"), num_samples, gen) for p in metapaths]
    schema = {}
    for t in graph.x:
        if t == TARGET:
            continue
        e = type_edges(graph, t, TARGET)
        if e.numel():
            schema[t] = e
    return Views(metapaths=mps, schema=schema)


def stratified_split(
    y: torch.Tensor, train: float, valid: float, seed: int
) -> dict[str, torch.Tensor]:
    """train/valid fractions of all target nodes; test is the rest (Sec. 4.3)."""
    idx = np.arange(len(y))
    rest, tr = train_test_split(
        idx, test_size=train, stratify=y.numpy(), random_state=seed
    )
    te, va = train_test_split(
        rest, test_size=valid / (1 - train), stratify=y[rest].numpy(), random_state=seed
    )
    return {k: torch.as_tensor(np.sort(v)) for k, v in
            (("train", tr), ("valid", va), ("test", te))}
