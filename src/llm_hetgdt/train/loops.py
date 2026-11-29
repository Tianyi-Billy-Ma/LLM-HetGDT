"""Training: pre-training (Sec. 3.1), prompt tuning (Sec. 3.2.3, Alg. 1) and the
baselines. All full-batch; model selection = best validation Macro-F1
(assumption A7), then test at that checkpoint.
"""

import copy
import logging

import torch
import torch.nn.functional as F
from torch import nn

from llm_hetgdt.data.schema import TARGET, HetGraph
from llm_hetgdt.data.views import Views
from llm_hetgdt.eval.metrics import evaluate
from llm_hetgdt.models import baselines
from llm_hetgdt.models.heco import HeCo
from llm_hetgdt.models.prompt import LLMHetGDT

log = logging.getLogger(__name__)
NUM_CLASSES = 2


def pretrain(graph: HetGraph, views: Views, cfg: dict, seed: int) -> HeCo:
    torch.manual_seed(seed)
    in_dims = {t: v.shape[1] for t, v in graph.x.items()}
    model = HeCo(
        in_dims, cfg["dim"], len(views.metapaths),
        [t for t in in_dims if t != TARGET], cfg["tau"], cfg["feat_drop"], cfg["attn_drop"],
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    n = graph.num(TARGET)
    for epoch in range(cfg["epochs"]):
        model.train()
        # Eq. 1 over a random batch of target nodes (assumption A2: full N x N
        # similarity does not fit for 28k users).
        batch = torch.randperm(n)[: cfg["batch_size"]]
        loss = model.loss(graph.x, views, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 50 == 0:
            log.info("pretrain epoch %d loss %.4f", epoch, loss.item())
    return model.eval()


def _fit(model: nn.Module, step, predict, split, y, cfg) -> dict:
    """Generic loop: `step()` returns the training loss, `predict()` returns
    predicted labels for all target nodes."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best, best_state = -1.0, None
    for _ in range(cfg["epochs"]):
        model.train()
        loss = step()
        opt.zero_grad()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = predict()
        f1 = evaluate(y[split["valid"]], pred[split["valid"]])["macro_f1"]
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = predict()
    return {
        "valid": evaluate(y[split["valid"]], pred[split["valid"]]),
        "test": evaluate(y[split["test"]], pred[split["test"]]),
    }


def tune_prompt(encoder, aug_graph: HetGraph, aug_views: Views, train_idx, split, y, cfg):
    """Prompt tuning on G' (Sec. 3.2). `train_idx` already includes the
    synthetic users; `split`/`y` index the original users (G' keeps their ids)."""
    in_dims = {t: v.shape[1] for t, v in aug_graph.x.items()}
    model = LLMHetGDT(encoder, in_dims, cfg["dim"], NUM_CLASSES, len(aug_views.metapaths), cfg)
    y_aug = aug_graph.y
    model.init_prototypes(aug_graph.x, aug_views, train_idx, y_aug[train_idx])
    n = len(y)

    def step():
        z = model.embed(aug_graph.x, aug_views)
        return model.loss(model.logits(z[train_idx]), y_aug[train_idx])

    def predict():
        return model.logits(model.embed(aug_graph.x, aug_views))[:n].argmax(-1)

    return _fit(model, step, predict, split, y, cfg)


def train_gcn(graph: HetGraph, views: Views, split, cfg, seed):
    torch.manual_seed(seed)
    x, y = graph.x[TARGET], graph.y
    edges = torch.unique(torch.cat(views.metapaths, 1), dim=1)
    model = baselines.GCN(x.shape[1], cfg["dim"], NUM_CLASSES, cfg["dropout"])
    tr = split["train"]
    return _fit(
        model,
        lambda: F.cross_entropy(model(x, edges)[tr], y[tr]),
        lambda: model(x, edges).argmax(-1),
        split, y, cfg,
    )


def train_heco_classifier(encoder: HeCo, graph, views, split, cfg, seed, imbalance: str):
    """HeCo (G3) and the G4 imbalance fixes on frozen HeCo embeddings."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        z = encoder.embed(graph.x, views)
    y, tr = graph.y, split["train"]
    model = baselines.MLP(z.shape[1], NUM_CLASSES, 2, cfg["dropout"], "none")
    weight = baselines.class_weights(y[tr], NUM_CLASSES) if imbalance == "reweight" else None

    def step():
        zt, yt = z[tr], y[tr]
        if imbalance == "oversample":
            zt, yt = baselines.oversample(zt, yt, gen)
        elif imbalance == "smote":
            zt, yt = baselines.smote(zt, yt, gen)
        return F.cross_entropy(model(zt), yt, weight=weight)

    return _fit(model, step, lambda: model(z).argmax(-1), split, y, cfg)
