# LLM-HetGDT

A re-implementation of **LLM-Empowered Class Imbalanced Graph Prompt Learning
for Online Drug Trafficking Detection** (Ma et al., Findings of ACL 2025;
[paper](https://aclanthology.org/2025.findings-acl.725/),
[arXiv](https://arxiv.org/abs/2503.01900)). The original code was lost, so this
was rebuilt from the paper. [`docs/method.md`](docs/method.md) maps every
component to its section, equation or table and lists the assumptions made
where the paper is silent.

The method has three steps:

1. Pre-train a HeCo-style HGNN contrastively on the unlabeled
   user/tweet/keyword graph.
2. Have an LLM write one synthetic user for each labelled minority user (drug
   trafficking participant), and pick which of the original user's neighbours
   it connects to.
3. Tune node, structure and class-prototype prompts on the augmented graph,
   with the encoder frozen.

## Data

The Twitter-HetDrug dataset is **private and not included**. The repo ships:

- a loader for your own copy (`LLM_HETGDT_DATA` or `data.root`; the format is
  in [`docs/data.md`](docs/data.md));
- a synthetic generator with the same schema, so the whole pipeline runs
  without the real data.

Numbers from synthetic runs mean nothing about the paper.

## Paper results (not reproducible without the private data)

Twitter-HetDrug, mean of 5 runs (Table 1 / Table 10):

| Model | Macro-F1 10% | GMean 10% | Macro-F1 20% | GMean 20% | Macro-F1 40% | GMean 40% |
|---|---|---|---|---|---|---|
| GCN | 55.74 | 53.92 | 58.38 | 56.43 | 60.94 | 59.72 |
| HeCo | 62.93 | 60.85 | 64.83 | 63.21 | 67.94 | 66.52 |
| Re-weighting | 60.72 | 60.31 | 62.38 | 63.07 | 65.05 | 65.91 |
| Over-sampling | 63.79 | 62.27 | 65.10 | 63.08 | 68.35 | 67.39 |
| SMOTE | 64.25 | 62.17 | 66.94 | 63.62 | 69.24 | 66.77 |
| PC-GNN | 65.98 | 63.84 | 67.52 | 64.71 | 70.59 | 71.94 |
| HGPrompt | 66.85 | 64.37 | 67.97 | 66.08 | 69.72 | 69.42 |
| **LLM-HetGDT** | **70.52 ± 1.58** | **71.69 ± 2.50** | **71.36 ± 1.72** | **73.87 ± 1.45** | **74.06 ± 2.74** | **76.24 ± 2.85** |

Of these rows, this repo implements GCN, HeCo, Re-weighting, Over-sampling,
SMOTE and LLM-HetGDT, plus the Fig. 3 ablations A1-A4. The baselines run with
one shared setting rather than the paper's grid search
([`docs/method.md`](docs/method.md), A10).

## Setup and run

```sh
uv sync
uv run pytest                          # component tests + CPU smoke test (~10 s)
scripts/run.sh configs/synthetic.yaml  # full pipeline on synthetic data (~2 min CPU)

# On your private copy, with a local LLM endpoint (docs/data.md):
uv sync --extra llm
LLM_HETGDT_DATA=/path/to/twitter-hetdrug scripts/run.sh configs/twitter_10.yaml
```

**`prompt.schema_view`** (default `false`) chooses between two readings of the
paper:

- `false` follows Sec. 3.1: Z is the meta-path view only, so the Eq. 7 prompts
  on tweets and keywords have no effect and are not built.
- `true` adds the schema-view embedding to Z during prompt tuning, so those
  prompts train.

See [`docs/method.md`](docs/method.md), A20.

Each run writes `outputs/<config>-<date>/` with `config.yaml`, `encoder.pt` and
`results.json`. `results.json` has per-run and mean ± std test Macro-F1 and
GMean for every method in `methods:`.

## Layout

```
src/llm_hetgdt/
├── main.py            # entry point: pretrain -> per run: split, augment, tune, baselines
├── data/              # schema, private loader, synthetic generator, meta-path views, LLM augmentation
├── models/            # HeCo encoder, prompt model, PMA / attention layers, baselines
├── train/loops.py     # pre-training, prompt tuning, baseline training
└── eval/metrics.py    # Macro-F1, GMean
configs/               # twitter_{10,20,40}.yaml (paper Table 12), synthetic.yaml
docs/                  # method.md, data.md
scripts/run.sh
tests/
```

## Citation

```bibtex
@inproceedings{ma2025llmhetgdt,
  title     = {{LLM}-Empowered Class Imbalanced Graph Prompt Learning for Online Drug Trafficking Detection},
  author    = {Ma, Tianyi and Qian, Yiyue and Wang, Zehong and Zhang, Zheyuan and Zhang, Chuxu and Ye, Yanfang},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year      = {2025}
}
```
