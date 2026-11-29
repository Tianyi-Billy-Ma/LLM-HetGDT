# Data

Twitter-HetDrug is private (it describes real social media users) and is not
in this repo or its history. Do not commit it, any user or tweet IDs, any texts,
or the LLM cache made from them. `data/` and `outputs/` are gitignored.

## Using your own copy

Set the location in the config (`data.root`) or in the environment:

```sh
export LLM_HETGDT_DATA=/path/to/twitter-hetdrug
uv run python -m llm_hetgdt.main configs/twitter_10.yaml
```

The loader is `src/llm_hetgdt/data/twitter_hetdrug.py`. It expects the layout
the original code read:

| File | Content |
|---|---|
| `raw/user_embeddings.pkl` | `{"ids": [...], "embeddings": array [N_user, 384]}` |
| `raw/tweet_embeddings.pkl` | same, for tweets |
| `raw/keyword_embeddings.pkl` | same, for keywords |
| `raw/edges.json` | `[{"source_id": "user_…", "target_id": "tweet_…", "relation": "user-post-tweet"}, ...]` |
| `raw/labels.json` | `{"user_…": "Negative" \| "Seller" \| "Buyer" \| "Related"}`, one entry per user |
| `raw/texts.json` | optional `{node_id: text}`; only the LLM augmentation step needs it |

- **Node ids** are `<type>_<anything>`, with type one of user, tweet, keyword.
- **Relations** are `<src>-<name>-<dst>`. The names are free; meta-paths only
  use node types.
- **Labels.** `Negative` maps to benign (0). Every other label maps to
  participant (1).
- **User text** (for Eq. 2) should read
  `Username: …; User ID: …; User Profile: …`. Tweet text is the tweet content.
  Keyword text is the keyword.

## Real LLM augmentation

```sh
uv sync --extra llm
cp .env.example .env   # set OPENAI_BASE_URL (e.g. a local vLLM serving Llama-3.1-70B-Instruct)
set -a; . ./.env; set +a
```

Responses are cached in `outputs/llm_cache.json`, keyed by prompt hash. The
cache holds generated text about real users, so it must stay out of git (it
does, under `outputs/`). Prefer a local endpoint: pointing `OPENAI_BASE_URL` at
a hosted API sends user profiles and tweets to that provider.

## Synthetic data

`data/synthetic.py` builds a graph with the same schema: 3 node types, the 6
relations, 384-d features and 11.9% participants. It has planted signal so the
pipeline can be exercised (`configs/synthetic.yaml`). It also carries
placeholder texts. Its numbers say nothing about the paper.
