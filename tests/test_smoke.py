"""A few steps of pre-training, augmentation, prompt tuning, baselines and
evaluation on a tiny synthetic graph, on CPU."""

import json
from pathlib import Path

import yaml

from llm_hetgdt.main import main


def test_pipeline_end_to_end(tmp_path):
    cfg = yaml.safe_load(Path("configs/synthetic.yaml").read_text())
    cfg["data"]["synthetic"] = {"num_users": 120, "num_tweets": 300, "num_keywords": 12, "seed": 0}
    cfg["num_runs"] = 1
    cfg["split"]["train"] = 0.3
    for k in ("pretrain", "prompt", "baseline"):
        cfg[k]["epochs"] = 3
    cfg["pretrain"]["dim"] = cfg["baseline"]["dim"] = 32
    path = tmp_path / "smoke.yaml"
    path.write_text(yaml.safe_dump(cfg))

    out = main([str(path), "--out", str(tmp_path / "out")])
    res = json.loads((out / "results.json").read_text())
    assert set(res["summary"]) == set(cfg["methods"])
    for s in res["summary"].values():
        assert 0 <= s["macro_f1"]["mean"] <= 100 and 0 <= s["gmean"]["mean"] <= 100
