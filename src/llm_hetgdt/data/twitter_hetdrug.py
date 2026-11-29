"""Loader for the private Twitter-HetDrug dataset.

The data is not distributed. Point `data.root` in the config (or the
`LLM_HETGDT_DATA` env var) at your own copy, laid out as the original code
read it (see docs/data.md):

    <root>/raw/edges.json                 [{"source_id", "target_id", "relation"}, ...]
    <root>/raw/user_embeddings.pkl        {"ids": [...], "embeddings": [N, 384]}
    <root>/raw/tweet_embeddings.pkl       same
    <root>/raw/keyword_embeddings.pkl     same
    <root>/raw/labels.json                {user_id: "Negative"|"Seller"|"Buyer"|"Related"}
    <root>/raw/texts.json                 optional {node_id: text}, for LLM augmentation

Node ids are "<type>_<anything>"; relations are "<src>-<name>-<dst>".
"""

import json
import os
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from llm_hetgdt.data.schema import BENIGN, NODE_TYPES, PARTICIPANT, HetGraph

ENV_VAR = "LLM_HETGDT_DATA"


def resolve_root(root: str | None) -> Path:
    root = root or os.environ.get(ENV_VAR)
    if not root:
        raise ValueError(f"set data.root in the config or the {ENV_VAR} env var")
    return Path(root).expanduser()


def load_twitter_hetdrug(root: str | None = None) -> HetGraph:
    raw = resolve_root(root) / "raw"
    index, x = {}, {}
    for t in NODE_TYPES:
        with open(raw / f"{t}_embeddings.pkl", "rb") as f:
            d = pickle.load(f)  # trusted: your own data
        index[t] = {nid: i for i, nid in enumerate(d["ids"])}
        x[t] = torch.as_tensor(np.asarray(d["embeddings"]), dtype=torch.float)

    pairs = defaultdict(list)
    for e in json.loads((raw / "edges.json").read_text()):
        src_t, name, dst_t = e["relation"].split("-")
        assert e["source_id"].split("_")[0] == src_t, e
        assert e["target_id"].split("_")[0] == dst_t, e
        pairs[(src_t, name, dst_t)].append(
            (index[src_t][e["source_id"]], index[dst_t][e["target_id"]])
        )
    edges = {r: torch.unique(torch.tensor(p).T, dim=1) for r, p in pairs.items()}

    # Binary task: the original code mapped Seller/Buyer/Related -> participant.
    labels = json.loads((raw / "labels.json").read_text())
    y = torch.full((x["user"].shape[0],), -1, dtype=torch.long)
    for uid, label in labels.items():
        y[index["user"][uid]] = BENIGN if label == "Negative" else PARTICIPANT
    assert (y >= 0).all(), "every user node needs a label"

    text = None
    if (raw / "texts.json").exists():
        texts = json.loads((raw / "texts.json").read_text())
        text = {t: [""] * len(index[t]) for t in NODE_TYPES}
        for nid, s in texts.items():
            t = nid.split("_")[0]
            text[t][index[t][nid]] = s
    return HetGraph(x=x, edges=edges, y=y, text=text).validate()
