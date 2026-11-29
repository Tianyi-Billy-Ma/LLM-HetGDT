# LLM-HetGDT: method as implemented

Source: Ma, Qian, Wang, Zhang, Zhang, Ye. *LLM-Empowered Class Imbalanced Graph
Prompt Learning for Online Drug Trafficking Detection.* Findings of ACL 2025
([anthology](https://aclanthology.org/2025.findings-acl.725/),
[arXiv 2503.01900](https://arxiv.org/abs/2503.01900)). Section, equation and
table numbers below are the arXiv v1 numbers. The official code repo
(`GraphResearcher/LLM-HetGDT`) holds only a README. This repo's first commit
(`aafb7aa`) has an earlier draft of the code (`iHGT`). Where the paper is
silent, that draft was used as evidence and is cited as "draft".

## Task and data (Sec. 4.1, App. B, Tables 5-6)

- Heterogeneous graph G = (V, E, X, A, R) with node types A = {user, tweet,
  keyword}. Users are the targets.
- Six relations: R1 user-follow-user, R2 user-post-tweet, R3 user-engage-tweet,
  R4 user-profile-keyword, R5 tweet-include-keyword, R6 tweet-tag-keyword.
- Features: SentenceBert embeddings of each node's text, d = 384.
- Binary labels: participant (minority, 11.9%) vs benign. Table 6 lists 28,839
  users (3,437 participants), 118,697 tweets and 288 keywords.
- Splits: 10/20/40% of users for training, 10% for validation, the rest for
  testing (Sec. 4.3). Five runs, mean reported (Sec. 4.2).
- Metrics: Macro-F1 and GMean (Sec. 4.2).

Code: `data/schema.py`, `data/twitter_hetdrug.py`, `data/synthetic.py`,
`data/views.py`, `eval/metrics.py`.

## Stage 1: pre-train the HGNN (Sec. 3.1, Eq. 1, Alg. 1)

- Type-specific projection: X̃^A = X^A W^A + b^A. Then ELU and feature dropout,
  as in HeCo and the draft.
- HeCo encoder (Wang et al. 2021):
  - **Meta-path view**: one GCN layer with PReLU per meta-path, fused by
    semantic attention, giving z^mp.
  - **Network-schema view**: intra-type attention over each user's tweet and
    keyword neighbours, fused by semantic attention, giving z^sc.
- Meta-paths (App. D.3): User-Tweet-User, User-Tweet-Keyword-Tweet-User,
  User-Keyword-User.
- Loss (Eq. 1): temperature-scaled contrastive loss between z^mp_i and z^sc_j
  (cosine similarity), with (i, i) as the positive pair. As in HeCo, both views
  go through a 2-layer projection head first.
- The pre-trained encoder outputs Z = z^mp. Pre-training uses only the original
  graph G, without labels.

Code: `models/heco.py`, `train/loops.py::pretrain`.

## Stage 2: prompt tuning (Sec. 3.2, Alg. 1)

The encoder is frozen. Gradients still flow through it into the node prompt.

### HG augmentation via LLM (Sec. 3.2.1, Eqs. 2-4, Tables 8-9)

For every labelled training user v_i in the minority class:

1. t'_i = LLM(Prompt_node(t_i)) (Eq. 2). The instruction is quoted verbatim
   from Table 8.
2. x'_i = SentenceBert(t'_i) (Eq. 3).
3. For each neighbour type, the LLM chooses which of v_i's neighbours v'_i
   connects to: e = LLM(Prompt_edge(t'_i, t_j)) (Eq. 4). The instruction is
   quoted verbatim from Table 9.

The result is G' = G plus the synthetic users and their edges. G' is used only
for prompt tuning, and the synthetic users are added to the training set as
participants. The LLM is Llama-3.1-70B-Instruct at temperature 0 (Sec. 4.2).

Code: `data/augment.py`. The `llm` backend implements these steps. The `noise`
backend is an offline stand-in for synthetic runs and tests (see below) and is
not the paper's method.

### Prompting function (Sec. 3.2.2)

- **Node prompt** (Eqs. 5-7). Each class C has its own feature tokens
  F^C ∈ R^{K×d_T}.
  - F̄^C = Att(X, F^C) (Eq. 5; Att is Eq. 13).
  - X̂_i = X_i + PMA({F̄^C}) (Eq. 6; PMA is Eqs. 14-17, one seed, h heads).
  - Every other type A has tokens F^A ∈ R^{K×d_A}, and
    X̂^A = X^A + Att(X^A, F^A) (Eq. 7).
    These tokens only exist when `prompt.schema_view: true` (A20).
- **Structure prompt** (Eqs. 8-9): H^P_i = PMA({Z_j : j ∈ N^P(i)}) for each
  meta-path P, then S = SM-Att({H^P}) (semantic attention, Eqs. 18-20).
- **Drug trafficking prompt** (Eq. 10): class prototypes C = [p, n] ∈ R^{2×d}.
  Each prototype starts as the mean embedding of the labelled nodes of its
  class.

### Objective (Sec. 3.2.3, Eqs. 11-12)

- An MLP projects Z, S and C into the sample embedding space.
- Z' = Z + δS.
- L_ce is the Eq. 1 contrastive loss between Z' and the prototypes, i.e.
  softmax cross-entropy over cos(Z'_i, c)/τ.
- L_o = ||C Cᵀ − I||²_F (Eq. 11).
- L_pt = L_ce + λ L_o (Eq. 12).
- Prediction: the most similar prototype.

Code: `models/prompt.py`, `models/layers.py`, `train/loops.py::tune_prompt`.

### Ablations (Sec. 4.4, Fig. 3)

| Variant | What is removed |
|---|---|
| A1 | all prompts |
| A2 | drug trafficking prompt (replaced by a linear classifier with cross-entropy) |
| A3 | node prompt |
| A4 | structure prompt |

Methods `llm_hetgdt-A1` … `llm_hetgdt-A4` in `main.py`.

## Hyper-parameters (Sec. 4.2, Tables 11-12)

All methods: Adam, a fixed 500 epochs, 5 runs. Best LLM-HetGDT settings from
Table 12, also in `configs/twitter_{10,20,40}.yaml`:

| Train | Dim | Layers | Norm | LR | Decay | Dropout | Heads | K | δ | λ |
|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 256 | 3 | layer | 1e-3 | 1e-4 | 0.1 | 4 | 10 | 5e-2 | 1e-3 |
| 20% | 512 | 2 | layer | 1e-3 | 1e-5 | 0.5 | 1 | 15 | 5e-2 | 1e-3 |
| 40% | 512 | 3 | layer | 1e-4 | 1e-5 | 0.5 | 1 | 10 | 5e-2 | 1e-3 |

Grid searched for every model (Table 11): hidden dim {128, 256, 512, 1024},
layers {1, 2, 3}, norm {none, batch, layer}, LR {1e-2, 1e-3, 1e-4}, decay
{0, 1e-5, 1e-4, 1e-3}, dropout {0, 0.1, 0.5, 0.8}, heads {1, 2, 4, 8}. This
repo ships the Table 12 values and no grid search.

## Baselines and metrics

Implemented, because they are cheap with this code:

- **GCN** (G1): 2 GCN layers on the union of the meta-path graphs over user
  features, then a 2-layer MLP (App. E).
- **HeCo** (G3): frozen pre-trained Z, then a 2-layer MLP.
- **Re-weighting, Over-sampling, SMOTE** (G4): applied to the HeCo embeddings
  and classifier.

Not implemented: GAT, GIN, HetGNN, HAN, HGT, DMGI, HGMAE, MetaHG, GraphENS,
GraphSMOTE, PC-GNN, GPPT, Self-Pro, GraphPrompt, HGPrompt, and the
KG-GPT-prompted LLMs.

Metrics: Macro-F1 (sklearn) and GMean, the geometric mean of per-class recall
(√(TPR·TNR) in the binary case), both in percent.

## Assumptions (not fixed by the paper)

Tags such as `[A3]` in configs and code refer to this list.

- **A1 Loss form.** Eq. 1 as printed has no log and so is not NT-Xent. We use
  the standard −log softmax form (GraphCL/NT-Xent, which the paper cites). The
  positive is only (i, i), as Eq. 1 says. The draft used HeCo's follow-edge
  positives with both directions weighted by λ; we did not copy that.
- **A2 Pre-training batches.** Eq. 1 is computed on a random batch of
  `batch_size` = 4096 target nodes per step, because the full N×N similarity
  matrix does not fit for 28k users. The encoder itself runs full-graph. This
  changes Eq. 1: anchors and negatives both come from the batch, and each step
  sees 4096 anchors rather than all N.
- **A3 Meta-path neighbours.** The paper gives only the three meta-paths. We
  merge all relations between two node types into one adjacency (e.g. U-T =
  post ∪ engage; T-K = include ∪ tag). Neighbours come from 10 uniform random
  walks per node per meta-path. Walk endpoints are not a uniform sample of the
  distinct reachable neighbours: well-connected neighbours are hit more often.
  Exact UTKTU products would be nearly dense; the draft also sampled
  (`AddMetaPaths(max_sample=5)`). The sampled graph is symmetrised (meta-paths
  like UTU are symmetric relations) and gets self loops. On it, HeCo's
  meta-path layers and the GCN baseline use the standard GCN operator
  D^-1/2 (A+I) D^-1/2 (Kipf & Welling 2017, which HeCo uses).
- **A4 σ in Att (Eq. 13)** is LeakyReLU (from the draft). Feature and class
  tokens are initialised U(−1, 1) (draft).
- **A5 Projection MLP.** One MLP, shared by Z, S and C, with Table 12's
  "Layers" and "Normalize". The PMA's internal MLP also uses "Layers", always
  with LayerNorm. Z' = MLP(Z) + δ·MLP(S). The draft's contrastive head also
  shared one linear layer between nodes and prototypes.
- **A6 Values the paper does not report:** pre-training learning rate (1e-3),
  weight decay (0), feature/attention dropout (0.1), and τ (0.5, in both
  stages).
- **A7 Model selection.** Train for the fixed number of epochs, keep the
  checkpoint with the best validation Macro-F1, and report test results at that
  checkpoint (the draft monitored validation Macro-F1). Full-batch training.
- **A8 SentenceBert model.** `all-MiniLM-L6-v2`, chosen because it is 384-d.
  Use whatever model produced your stored embeddings.
- **A9 LLM prompt plumbing:**
  - We append one output-format line to each verbatim instruction: user fields
    for the node prompt, and `Selected Neighbors: [..]` for the edge prompt, in
    the output format shown in Table 14.
  - Neighbours are listed 20 per prompt.
  - User text is "Username; User ID; User Profile" (Sec. 3.2.1).
  - Each synthetic user copies the relation types (follow / post / engage /
    profile) the original user had to the neighbours it selects.
  - There is one synthetic user per labelled training participant, as the
    paper describes. The paper does not say whether more were generated.
- **A10 Baseline settings.** One shared setting with no grid search: dim from
  Table 12, dropout 0.5, LR 1e-3, decay 1e-5. So the baseline numbers here are
  not the paper's tuned numbers.
- **A11 Re-weighting** uses inverse class frequency (normalised), as a
  surrogate. The paper cites class-balanced loss (Cui et al. 2019) but gives no
  β; the two agree only in the β → 1 limit. SMOTE raises an error, rather than
  silently skipping, when a training class has a single sample: SMOTE cannot
  interpolate from one point.
- **A12 Labels.** The draft's raw labels are Negative / Seller / Buyer /
  Related. Like the draft, we map Negative to benign and the other three to
  participant.
- **A13 Prototype initialisation** (Eq. 10) uses Z from the frozen encoder on
  G' without the prompts, over the training nodes including the synthetic ones.
  L_o is applied to the raw prototypes C, not to the projected ones.
- **A14 PMA attention** (Eq. 16) uses no 1/√d scaling, as written. The
  Set Transformer paper does scale.
- **A15 One pre-training per config.** The encoder is pre-trained once, without
  labels, and shared by all five runs. Only the supervised stage is repeated
  per split. Sec. 4.2 says supervised methods were trained five times but does
  not say whether pre-training was repeated.
- **A16 The "HeCo" baseline** is our Eq. 1 encoder (single positive, one
  direction) plus a 2-layer MLP on the frozen embeddings. It is not a separate
  reproduction of original HeCo's bidirectional, multi-positive objective
  (App. E, G3).
- **A17 G4 baselines** (Re-weighting, Over-sampling, SMOTE) run on the frozen
  HeCo embeddings with the same 2-layer MLP. App. E does not say which backbone
  they used.
- **A18 Ablations without the drug trafficking prompt** (A1, A2) replace the
  prototype classifier with a linear layer trained by cross-entropy, and drop
  L_o. Sec. 4.4 does not say what replaces the removed prompt.
- **A19 Follow edges (R1) are not used** by any view. The meta-paths (App. D.3)
  never traverse user-follow-user, and the schema view covers only tweet and
  keyword neighbours. Follow edges that the LLM selects for synthetic users
  (Eq. 4) are added to G' but cannot affect these models.
- **A20 `prompt.schema_view` (decision 2026-11-29, chosen by the author).** The
  paper contradicts itself here. Sec. 3.1 adopts Z = z^mp, and the meta-path
  view reads only user features. Sec. 3.2.2 feeds prompted features of *all*
  types (Eq. 7) into the pre-trained HGNN. Under Z = z^mp, the tweet and keyword
  prompts can never reach Z or the loss. The draft at `aafb7aa` had the same
  dead path.
  - `false` (default): Z = z^mp, exactly as Sec. 3.1 says. The Eq. 7
    tweet/keyword tokens are not created, because they would get no gradient.
  - `true`: during prompt tuning and prototype initialisation, Z = z^mp + z^sc.
    The frozen schema-view encoder consumes the prompted tweet and keyword
    features, so the Eq. 7 tokens train. This departs from Sec. 3.1. The sum,
    rather than another way of combining the views, is our choice.
  - Pre-training is identical in both settings. `tests/test_components.py`
    checks that every trainable parameter gets a gradient under each setting.

## What the paper leaves open

- **A possible typo in Table 10.** At 40% training data, the "LLama 70B" row
  lists a Macro-F1 of 75.37. That is above LLM-HetGDT's 74.06, which the text
  says is best, and far from the row's other cells (about 64-65), so it is
  probably 65.37.
- **Neighbour sampling.** The paper gives no neighbour sampling for the
  network-schema view, and no meta-path instance counts.
- **Projection and injection order.** Where exactly the MLP sits relative to
  the δ injection (A5).
- **Node counts.** How the 54,680 collected users became the 28,839 users in
  the graph (App. B.2 vs Table 6).
- **Deployment evaluation** (Sec. 4.5, App. G). Not reproduced: it needs live
  Twitter data.
