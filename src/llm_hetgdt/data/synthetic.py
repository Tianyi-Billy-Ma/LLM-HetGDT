"""Synthetic Twitter-HetDrug-shaped graph so the full pipeline runs without the
private data. Shapes, relation types, feature size and class ratio follow the
paper (App. B, Table 6); the values are random and mean nothing.

Participants (label 1) get features shifted along a random "drug" direction,
follow each other more often, and their tweets lean on a subset of "drug"
keywords, so there is signal for the models to find.
"""

import torch

from llm_hetgdt.data.schema import HetGraph


def make_synthetic(
    num_users: int = 400,
    num_tweets: int = 1600,
    num_keywords: int = 40,
    dim: int = 384,
    participant_ratio: float = 0.119,  # Sec. 4.1: 11.9% participants
    seed: int = 0,
) -> HetGraph:
    g = torch.Generator().manual_seed(seed)

    def randn(*s):
        return torch.randn(*s, generator=g)

    def randint(hi, n):
        return torch.randint(0, hi, (n,), generator=g)

    y = (torch.rand(num_users, generator=g) < participant_ratio).long()
    y[:2] = 1  # at least two participants so stratified splits work
    drug = randn(dim)
    drug_kw = torch.arange(num_keywords // 4)  # first quarter = "drug" keywords

    x_user = randn(num_users, dim) + 1.0 * y[:, None] * drug
    author = randint(num_users, num_tweets)  # R2: each tweet has one author
    x_tweet = randn(num_tweets, dim) + 0.5 * y[author, None] * drug
    x_kw = randn(num_keywords, dim)
    x_kw[drug_kw] += drug

    # R1 follow: participants mostly follow participants (homophily, Sec. 3.2.2).
    part, ben = (y == 1).nonzero().flatten(), (y == 0).nonzero().flatten()
    src = randint(num_users, 4 * num_users)
    pick_part = (y[src] == 1) & (torch.rand(len(src), generator=g) < 0.7)
    dst = torch.where(
        pick_part,
        part[randint(len(part), len(src))],
        ben[randint(len(ben), len(src))],
    )
    keep = src != dst
    follow = torch.stack([src[keep], dst[keep]])

    post = torch.stack([author, torch.arange(num_tweets)])
    engage = torch.stack([randint(num_users, num_tweets), randint(num_tweets, num_tweets)])

    def keywords_for(owner_is_part, n):
        k = randint(num_keywords, n)
        k_drug = drug_kw[randint(len(drug_kw), n)]
        return torch.where(owner_is_part & (torch.rand(n, generator=g) < 0.6), k_drug, k)

    u_prof = randint(num_users, 2 * num_users)
    profile = torch.stack([u_prof, keywords_for(y[u_prof] == 1, len(u_prof))])
    t_inc = randint(num_tweets, 2 * num_tweets)
    include = torch.stack([t_inc, keywords_for(y[author[t_inc]] == 1, len(t_inc))])
    t_tag = randint(num_tweets, num_tweets // 2)
    tag = torch.stack([t_tag, keywords_for(y[author[t_tag]] == 1, len(t_tag))])

    edges = {
        ("user", "follow", "user"): follow,
        ("user", "post", "tweet"): post,
        ("user", "engage", "tweet"): engage,
        ("user", "profile", "keyword"): profile,
        ("tweet", "include", "keyword"): include,
        ("tweet", "tag", "keyword"): tag,
    }
    edges = {r: torch.unique(e, dim=1) for r, e in edges.items()}
    text = {
        "user": [
            f"Username: synth{i}; User ID: @synth{i}; User Profile: synthetic user {i}."
            for i in range(num_users)
        ],
        "tweet": [f"Text Content: synthetic tweet {i}." for i in range(num_tweets)],
        "keyword": [f"keyword{i}" for i in range(num_keywords)],
    }
    return HetGraph(
        x={"user": x_user, "tweet": x_tweet, "keyword": x_kw},
        edges=edges,
        y=y,
        text=text,
    ).validate()
