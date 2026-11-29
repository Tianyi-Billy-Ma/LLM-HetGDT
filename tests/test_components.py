"""One small check per non-trivial component."""

import json
import pickle

import numpy as np
import pytest
import torch

from llm_hetgdt.data.augment import augment, parse_selection
from llm_hetgdt.data.schema import HetGraph
from llm_hetgdt.data.synthetic import make_synthetic
from llm_hetgdt.data.twitter_hetdrug import load_twitter_hetdrug
from llm_hetgdt.data.views import sample_metapath, stratified_split
from llm_hetgdt.eval.metrics import evaluate
from llm_hetgdt.models import baselines
from llm_hetgdt.models.heco import contrastive_loss
from llm_hetgdt.models.layers import PMA, gcn_aggregate, segment_softmax


def tiny_graph() -> HetGraph:
    # users 0,1 share keyword 0; user 2 has keyword 1; user 3 has none.
    e = lambda *p: torch.tensor(p).T
    return HetGraph(
        x={"user": torch.randn(4, 8), "tweet": torch.randn(3, 8), "keyword": torch.randn(2, 8)},
        edges={
            ("user", "follow", "user"): e((0, 1)),
            ("user", "post", "tweet"): e((0, 0), (1, 1), (2, 2)),
            ("user", "profile", "keyword"): e((0, 0), (1, 0), (2, 1)),
            ("tweet", "include", "keyword"): e((0, 0)),
        },
        y=torch.tensor([1, 0, 1, 0]),
    ).validate()


def test_segment_softmax_normalises_per_segment():
    idx = torch.tensor([0, 0, 1, 2, 2, 2])
    a = segment_softmax(torch.randn(6, 3), idx, 3)
    assert torch.allclose(torch.zeros(3, 3).index_add(0, idx, a), torch.ones(3, 3))


def test_pma_is_permutation_invariant():
    pma = PMA(8, 2, 2, 0.0).eval()
    y, idx = torch.randn(5, 8), torch.tensor([0, 0, 0, 1, 1])
    perm = torch.tensor([2, 0, 1, 4, 3])
    assert torch.allclose(pma(y, idx, 2), pma(y[perm], idx[perm], 2), atol=1e-6)


def test_metapath_uku_neighbours_exact():
    e = sample_metapath(tiny_graph(), ["user", "keyword", "user"], 50, torch.Generator().manual_seed(0))
    got = {tuple(p) for p in e.T.tolist()}
    assert got == {(0, 0), (1, 0), (0, 1), (1, 1), (2, 2), (3, 3)}


def test_split_is_stratified_and_disjoint():
    y = torch.tensor([0] * 90 + [1] * 10)
    s = stratified_split(y, 0.2, 0.1, 0)
    assert [len(s[k]) for k in ("train", "valid", "test")] == [20, 10, 70]
    assert y[s["train"]].sum() == 2
    assert len(set(torch.cat(list(s.values())).tolist())) == 100


def test_noise_augmentation_links_only_to_original_neighbours():
    g = make_synthetic(num_users=100, num_tweets=300, num_keywords=12, dim=16)
    train = torch.arange(50)
    g2, new = augment(g, train, "noise", 0)
    assert len(new) == int(g.y[train].sum()) and (g2.y[new] == 1).all()
    for rel, e in g2.edges.items():
        old = {tuple(p) for p in g.edges[rel].T.tolist()}
        for s, d in e.T.tolist():
            if s >= g.num("user") and rel[0] == "user":
                src = new.tolist().index(s)
                orig = train[g.y[train] == 1][src].item()
                assert (orig, d) in old


def test_llm_augmentation_with_fake_llm():
    g = tiny_graph()
    g.text = {"user": [f"u{i}" for i in range(4)], "tweet": ["t0", "t1", "t2"], "keyword": ["k0", "k1"]}
    prompts = []

    def generate(p):
        prompts.append(p)
        return "Username: s; User ID: @s; User Profile: synth" if "Neighbor" not in p else "Selected Neighbors: [1]"

    g2, new = augment(g, torch.tensor([0, 1]), "llm", 0, generate, lambda t: torch.zeros(len(t), 8))
    assert new.tolist() == [4] and g2.text["user"][4].startswith("Username: s")
    assert g2.edges[("user", "profile", "keyword")][:, -1].tolist() == [4, 0]
    assert "ensuring variability" in prompts[0]


def test_parse_selection():
    assert parse_selection("Selected Neighbors: [2, 3, 4].\nReasons: ...", 3) == [1, 2]
    assert parse_selection("no idea", 3) == []


def test_contrastive_loss_prefers_aligned_views():
    z = torch.randn(16, 8)
    assert contrastive_loss(z, z, 0.5) < contrastive_loss(z, torch.randn(16, 8), 0.5)


def test_oversample_and_smote_balance_classes():
    z, y, gen = torch.randn(20, 4), torch.tensor([0] * 16 + [1] * 4), torch.Generator().manual_seed(0)
    for f in (baselines.oversample, baselines.smote):
        _, y2 = f(z, y, gen)
        assert torch.bincount(y2).tolist() == [16, 16]


def test_metrics():
    m = evaluate(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]))
    assert np.isclose(m["gmean"], 100 * np.sqrt(0.5 * 1.0))


def test_private_loader_reads_documented_format(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for t, n in (("user", 3), ("tweet", 2), ("keyword", 1)):
        with open(raw / f"{t}_embeddings.pkl", "wb") as f:
            pickle.dump({"ids": [f"{t}_{i}" for i in range(n)], "embeddings": np.ones((n, 4))}, f)
    (raw / "edges.json").write_text(json.dumps([
        {"source_id": "user_0", "target_id": "tweet_1", "relation": "user-post-tweet"},
        {"source_id": "tweet_1", "target_id": "keyword_0", "relation": "tweet-tag-keyword"},
    ]))
    (raw / "labels.json").write_text(json.dumps({"user_0": "Seller", "user_1": "Negative", "user_2": "Buyer"}))
    monkeypatch.setenv("LLM_HETGDT_DATA", str(tmp_path))
    g = load_twitter_hetdrug()
    assert g.y.tolist() == [1, 0, 1]
    assert g.edges[("user", "post", "tweet")].tolist() == [[0], [1]]
    assert g.text is None


def test_gcn_aggregate_uses_symmetric_normalisation():
    # Path 0-1-2 with self loops, constant features: D^-1/2 (A+I) D^-1/2 1.
    e = torch.tensor([[0, 1, 1, 2, 0, 1, 2], [1, 0, 2, 1, 0, 1, 2]])
    out = gcn_aggregate(torch.ones(3, 1), e, 3).flatten()
    assert torch.allclose(out, torch.tensor([0.90825, 1.14983, 0.90825]), atol=1e-4)


def test_metapath_edges_are_symmetric_with_self_loops():
    g = make_synthetic(num_users=50, num_tweets=150, num_keywords=8, dim=8)
    e = sample_metapath(g, ["user", "tweet", "user"], 3, torch.Generator().manual_seed(0))
    pairs = {tuple(p) for p in e.T.tolist()}
    assert all((d, s) in pairs for s, d in pairs)
    assert all((i, i) in pairs for i in range(50))


def test_smote_rejects_singleton_class():
    z, y = torch.randn(10, 4), torch.tensor([0] * 9 + [1])
    with pytest.raises(ValueError, match="SMOTE needs >= 2"):
        baselines.smote(z, y, torch.Generator().manual_seed(0))


@pytest.mark.parametrize("schema_view", [False, True])
def test_prompt_gradient_flow(schema_view):
    """Every trainable prompt parameter gets a gradient (review P1). With
    schema_view=False (Sec. 3.1, Z = z^mp) there are no tweet/keyword tokens;
    with True they exist and train (A20)."""
    from pathlib import Path

    import yaml

    from llm_hetgdt.data.views import build_views
    from llm_hetgdt.models.prompt import LLMHetGDT
    from llm_hetgdt.train import loops

    cfg = yaml.safe_load(Path("configs/synthetic.yaml").read_text())
    g = make_synthetic(num_users=80, num_tweets=200, num_keywords=10, dim=16)
    views = build_views(g, cfg["metapaths"], 3, 0)
    enc = loops.pretrain(g, views, {**cfg["pretrain"], "dim": 16, "epochs": 1}, 0)
    pcfg = {**cfg["prompt"], "dim": 16, "heads": 1, "dropout": 0.0, "schema_view": schema_view}
    model = LLMHetGDT(enc, {t: x.shape[1] for t, x in g.x.items()}, 16, 2, 3, pcfg)
    model.init_prototypes(g.x, views, torch.arange(40), g.y[:40])
    z = model.embed(g.x, views)
    model.loss(model.logits(z[:40]), g.y[:40]).backward()

    assert set(model.type_tokens) == ({"tweet", "keyword"} if schema_view else set())
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_gcn_baseline_adds_bias_after_aggregation():
    # Zero weights, bias 1 in both layers: A_norm H W + b must give exactly 1 on
    # every node even with unequal degrees (path 0-1-2 with self loops); adding
    # the bias before aggregation would give [0.908, 1.150, 0.908].
    e = torch.tensor([[0, 1, 1, 2, 0, 1, 2], [1, 0, 2, 1, 0, 1, 2]])
    gcn = baselines.GCN(2, 3, 2, 0.0).eval()
    for lin in (gcn.l1, gcn.l2):
        torch.nn.init.zeros_(lin.weight)
        torch.nn.init.ones_(lin.bias)
    seen = []
    gcn.head.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    gcn(torch.randn(3, 2), e)
    assert torch.allclose(seen[0], torch.ones(3, 3))
