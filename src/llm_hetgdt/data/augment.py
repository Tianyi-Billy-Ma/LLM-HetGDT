"""HG augmentation via LLM (Sec. 3.2.1, Eqs. 2-4, App. C Tables 8-9).

For every *labelled training* user in the minority class, the LLM writes one
synthetic user (Eq. 2), SentenceBert encodes it (Eq. 3), and the LLM picks which
of the original user's neighbours the synthetic user connects to (Eq. 4). The
synthetic user copies the original user's relation types to those neighbours.

Two backends share this code path:
- `llm`: the paper's method (OpenAI-compatible endpoint, e.g. vLLM serving
  Llama-3.1-70B-Instruct, temperature 0; sentence-transformers encoder).
- `noise`: an offline stand-in for synthetic data and tests only (feature noise
  + a random half of the neighbours). It is NOT the paper's method.
"""

import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path

import torch

from llm_hetgdt.data.schema import PARTICIPANT, TARGET, HetGraph

NODE_INSTRUCTION = (  # App. C, Table 8 (verbatim)
    "Act as an expert in social network analysis, your task is to generate a "
    "synthetic user based on the given context, including username, user ID, and "
    "user profile. The generated synthetic user information should capture the key "
    "information in the original user while ensuring variability."
)
EDGE_INSTRUCTION = (  # App. C, Table 9 (verbatim)
    "Act as an expert in social network analysis; given the original user "
    "information, the connected neighbor information with neighbor type, and "
    "synthetic user information generated from the original user, your task is to "
    "determine which neighbors the synthetic user should connect to."
)
# Output-format lines are ours (assumption A9): the paper shows the
# "Selected Neighbors: [2, 3, 4]" output format in Table 14 but not how it was asked for.
NODE_FORMAT = "Answer only with: Username: ...; User ID: ...; User Profile: ..."
EDGE_FORMAT = "Answer with one line: Selected Neighbors: [<numbers>]."


def node_prompt(user_text: str) -> str:
    return f"Instruction: {NODE_INSTRUCTION}\n{NODE_FORMAT}\nContext: {user_text}"


def edge_prompt(orig: str, ntype: str, neighbours: list[str], synth: str) -> str:
    listed = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(neighbours))
    return (
        f"Instruction: {EDGE_INSTRUCTION}\n{EDGE_FORMAT}\n"
        f"Context:\nOriginal User Information: {orig}\n"
        f"Neighbor Type: {ntype.capitalize()}.\n"
        f"Neighbor Information:\n{listed}\n"
        f"Synthetic User Information: {synth}"
    )


def parse_selection(answer: str, n: int) -> list[int]:
    """'Selected Neighbors: [2, 3, 4]' -> [1, 2, 3] (0-based, in range)."""
    m = re.search(r"Selected Neighbors:\s*\[([^\]]*)\]", answer, re.IGNORECASE)
    nums = re.findall(r"\d+", m.group(1)) if m else []
    return sorted({int(k) - 1 for k in nums if 1 <= int(k) <= n})


class LLMBackend:
    """Eqs. 2-4 with a cached OpenAI-compatible chat endpoint."""

    def __init__(self, model: str, encoder: str, cache: str, chunk: int = 20):
        from openai import OpenAI  # optional dep: uv sync --extra llm
        from sentence_transformers import SentenceTransformer

        self.client = OpenAI(
            base_url=os.environ.get("OPENAI_BASE_URL"),
            api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY",
        )
        self.model, self.chunk = model, chunk
        self.encoder = SentenceTransformer(encoder)
        self.cache_path = Path(cache)
        self.cache = (
            json.loads(self.cache_path.read_text()) if self.cache_path.exists() else {}
        )

    def generate(self, prompt: str) -> str:
        key = hashlib.sha256(f"{self.model}\n{prompt}".encode()).hexdigest()
        if key not in self.cache:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,  # Sec. 4.2
            )
            self.cache[key] = r.choices[0].message.content
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache))
        return self.cache[key]

    def encode(self, texts: list[str]) -> torch.Tensor:
        return torch.as_tensor(self.encoder.encode(texts), dtype=torch.float)


def augment(
    graph: HetGraph,
    train_idx: torch.Tensor,
    backend: str,
    seed: int,
    generate: Callable[[str], str] | None = None,
    encode: Callable[[list[str]], torch.Tensor] | None = None,
    chunk: int = 20,
) -> tuple[HetGraph, torch.Tensor]:
    """Return G' (Sec. 3.2.1) and the indices of the synthetic user nodes."""
    src_users = train_idx[graph.y[train_idx] == PARTICIPANT]
    n0, m = graph.num(TARGET), len(src_users)
    new_ids = torch.arange(n0, n0 + m)
    gen = torch.Generator().manual_seed(seed)

    if backend == "noise":
        x_new = graph.x[TARGET][src_users]
        x_new = x_new + 0.1 * x_new.std() * torch.randn(x_new.shape, generator=gen)
        synth_text = None

        def keep(i, ntype, nbrs):
            mask = torch.rand(len(nbrs), generator=gen) < 0.5
            return nbrs[mask]
    elif backend == "llm":
        assert graph.text is not None, "LLM augmentation needs raw text (texts.json)"
        assert generate is not None and encode is not None
        text = graph.text
        synth_text = [generate(node_prompt(text[TARGET][u])) for u in src_users.tolist()]
        x_new = encode(synth_text)

        def keep(i, ntype, nbrs):
            out = []
            for s in range(0, len(nbrs), chunk):
                part = nbrs[s : s + chunk]
                ans = generate(edge_prompt(
                    text[TARGET][src_users[i]], ntype,
                    [text[ntype][j] for j in part.tolist()], synth_text[i],
                ))
                out += [part[k] for k in parse_selection(ans, len(part))]
            return torch.stack(out) if out else nbrs[:0]
    else:
        raise ValueError(f"unknown augmentation backend {backend!r}")

    # Neighbours of each source user per neighbour type, then copy the original
    # relation types for the kept ones.
    edges = {r: [e] for r, e in graph.edges.items()}
    for i, u in enumerate(src_users.tolist()):
        by_type: dict[str, list[tuple[tuple, int, int]]] = {}
        for rel, e in graph.edges.items():
            s, _, d = rel
            if s == TARGET:
                for j in e[1, e[0] == u].tolist():
                    by_type.setdefault(d, []).append((rel, 0, j))
            if d == TARGET:
                for j in e[0, e[1] == u].tolist():
                    by_type.setdefault(s, []).append((rel, 1, j))
        for ntype, links in by_type.items():
            nbrs = torch.tensor(sorted({j for _, _, j in links}))
            kept = set(keep(i, ntype, nbrs).tolist())
            for rel, side, j in links:
                if j in kept:
                    pair = [n0 + i, j] if side == 0 else [j, n0 + i]
                    edges[rel].append(torch.tensor(pair)[:, None])

    text = None
    if graph.text is not None:
        text = dict(graph.text)
        text[TARGET] = graph.text[TARGET] + (
            synth_text or [graph.text[TARGET][u] for u in src_users.tolist()]
        )
    x = dict(graph.x)
    x[TARGET] = torch.cat([graph.x[TARGET], x_new.to(graph.x[TARGET].dtype)])
    y = torch.cat([graph.y, torch.full((m,), PARTICIPANT, dtype=torch.long)])
    edges = {r: torch.unique(torch.cat(es, 1), dim=1) for r, es in edges.items()}
    return HetGraph(x=x, edges=edges, y=y, text=text).validate(), new_ids
