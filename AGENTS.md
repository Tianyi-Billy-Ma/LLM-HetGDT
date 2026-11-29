# AGENTS.md: LLM-HetGDT

Goal: a faithful, runnable re-implementation of LLM-HetGDT (Findings of ACL
2025). It pre-trains a HeCo-style HGNN, augments minority users with an LLM,
and does class-imbalanced heterogeneous graph prompt tuning for drug
trafficking detection. Code only: the dataset is private.

## Layout

- `src/llm_hetgdt/`: all logic.
  - `main.py`: the entry point, `uv run python -m llm_hetgdt.main configs/<name>.yaml`.
  - `data/`:
    - `schema.py`: the `HetGraph` every loader returns.
    - `twitter_hetdrug.py`: the private loader.
    - `synthetic.py`: a generator with the same schema.
    - `views.py`: meta-path and schema views, and the splits.
    - `augment.py`: LLM augmentation.
  - `models/`: `heco.py` (pre-training), `prompt.py` (LLM-HetGDT),
    `layers.py`, `baselines.py`.
  - `train/loops.py`: training. `eval/metrics.py`: evaluation.
- `scripts/`: shell scripts only.
- `configs/`: one YAML per experiment; the only place hyper-parameters live.
- `docs/method.md`: the paper-to-code map and the numbered assumptions (A1…).
- `docs/data.md`: the private data format.
- `data/` and `outputs/`: gitignored. `data/` holds local private data only;
  `outputs/` holds everything produced by running.

## Rules

- **The repo is public.** Never commit Twitter-HetDrug data, user or tweet IDs,
  texts, embeddings, LLM caches or credentials. Synthetic data comes from
  `data/synthetic.py` at run time; do not commit generated files.
- **Change the method only with the paper.** A change must cite the paper
  section or equation. If the paper is silent, add or update an assumption in
  `docs/method.md` and tag the code or config line with it (`A#`).
- Use uv only: `uv sync`, `uv run`, `uv add`. Never `pip`. The LLM extras are
  `uv sync --extra llm`.
- **Every experiment is a config in `configs/` plus a git commit.** Outputs go
  to `outputs/<config-name>-<date>/` with the config copied in.
- Secrets live in `.env` (gitignored; the template is `.env.example`).
- Stage by explicit path, never `git add -A`.
- `uv run pytest` and `uv run ruff check .` must pass before a commit.

## Engineering principles

- Choose the simplest implementation that fully meets the current requirement.
- Do not keep obsolete paths, shims or fallbacks; delete them.
- Prefer maintained third-party libraries over local reimplementations.
- Grow in working layers: each step runnable and verified before the next.
