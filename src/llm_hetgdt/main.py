"""Entry point: uv run python -m llm_hetgdt.main configs/<name>.yaml

Pre-train once on the unlabeled original graph G, then for each run: a fresh
stratified split, HG augmentation on that split's labelled minority users,
prompt tuning on G', and the configured baselines. Writes
outputs/<config>-<date>/results.json.
"""

import argparse
import json
import logging
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml

from llm_hetgdt.data.augment import LLMBackend, augment
from llm_hetgdt.data.schema import TARGET, HetGraph
from llm_hetgdt.data.synthetic import make_synthetic
from llm_hetgdt.data.twitter_hetdrug import load_twitter_hetdrug
from llm_hetgdt.data.views import build_views, stratified_split
from llm_hetgdt.train import loops

log = logging.getLogger("llm_hetgdt")

# Fig. 3 ablations: A1 no prompts, A2 no drug trafficking (class) prompt,
# A3 no node prompt, A4 no structure prompt.
ABLATIONS = {
    "llm_hetgdt": {},
    "llm_hetgdt-A1": {"node_prompt": False, "structure_prompt": False, "class_prompt": False},
    "llm_hetgdt-A2": {"class_prompt": False},
    "llm_hetgdt-A3": {"node_prompt": False},
    "llm_hetgdt-A4": {"structure_prompt": False},
}
HECO_CLASSIFIERS = {"heco": "none", "reweight": "reweight", "oversample": "oversample", "smote": "smote"}


def load_graph(cfg: dict) -> HetGraph:
    if cfg["source"] == "synthetic":
        return make_synthetic(**cfg.get("synthetic", {}))
    if cfg["source"] == "twitter_hetdrug":
        return load_twitter_hetdrug(cfg.get("root"))
    raise ValueError(f"unknown data source {cfg['source']!r}")


def run(cfg: dict, out: Path) -> dict:
    seed = cfg["seed"]
    torch.manual_seed(seed)
    graph = load_graph(cfg["data"])
    log.info("graph: %s", {t: v.shape[0] for t, v in graph.x.items()})
    views = build_views(graph, cfg["metapaths"], cfg["metapath_samples"], seed)

    methods = cfg["methods"]
    encoder = None
    if any(m in ABLATIONS or m in HECO_CLASSIFIERS for m in methods):
        encoder = loops.pretrain(graph, views, cfg["pretrain"], seed)
        torch.save(encoder.state_dict(), out / "encoder.pt")

    backend = None
    aug_cfg = cfg["augment"]
    if aug_cfg["backend"] == "llm" and any(m in ABLATIONS for m in methods):
        backend = LLMBackend(aug_cfg["model"], aug_cfg["encoder"], aug_cfg["cache"], aug_cfg["chunk"])

    runs = []
    for r in range(cfg["num_runs"]):
        split = stratified_split(graph.y, cfg["split"]["train"], cfg["split"]["valid"], seed + r)
        res = {}
        if any(m in ABLATIONS for m in methods):
            aug_graph, new_ids = augment(
                graph, split["train"], aug_cfg["backend"], seed + r,
                generate=backend and backend.generate, encode=backend and backend.encode,
                chunk=aug_cfg["chunk"],
            )
            aug_views = build_views(aug_graph, cfg["metapaths"], cfg["metapath_samples"], seed + r)
            train_idx = torch.cat([split["train"], new_ids])
            log.info("run %d: %d synthetic users", r, len(new_ids))
        for m in methods:
            torch.manual_seed(seed + r)
            if m in ABLATIONS:
                pcfg = {**cfg["prompt"], "dim": cfg["pretrain"]["dim"], **ABLATIONS[m]}
                res[m] = loops.tune_prompt(encoder, aug_graph, aug_views, train_idx, split, graph.y, pcfg)
            elif m in HECO_CLASSIFIERS:
                res[m] = loops.train_heco_classifier(
                    encoder, graph, views, split, cfg["baseline"], seed + r, HECO_CLASSIFIERS[m]
                )
            elif m == "gcn":
                res[m] = loops.train_gcn(graph, views, split, cfg["baseline"], seed + r)
            else:
                raise ValueError(f"unknown method {m!r}")
            log.info("run %d %s test %s", r, m, res[m]["test"])
        runs.append(res)

    summary = {
        m: {
            k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
            for k, v in {
                key: [run_[m]["test"][key] for run_ in runs] for key in ("macro_f1", "gmean")
            }.items()
        }
        for m in methods
    }
    return {"summary": summary, "runs": runs, "num_target_nodes": graph.num(TARGET)}


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

    cfg = yaml.safe_load(args.config.read_text())
    out = args.out or Path("outputs") / f"{args.config.stem}-{date.today():%Y-%m-%d}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    results = run(cfg, out)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    for m, s in results["summary"].items():
        print(f"{m:16s} Macro-F1 {s['macro_f1']['mean']:.2f} ± {s['macro_f1']['std']:.2f}"
              f"  GMean {s['gmean']['mean']:.2f} ± {s['gmean']['std']:.2f}")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main()
