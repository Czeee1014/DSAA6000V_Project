#!/usr/bin/env python3
"""
38_audit_cold_start_recommendation_concentration.py

Investigates the unusual exposure concentration observed in script 37,
especially any cold candidate repeatedly appearing in nearly every user's
Top-20 list.

This is a post-hoc descriptive audit on the already-used Cold Test set.
It does not train or tune a model.

Checks:
- Per-item Top-10/Top-20 exposure concentration and Gini/HHI.
- Whether a small number of candidates dominate Enhanced LightGCN exposure.
- Candidate item embedding norms and score contribution.
- Per-user score-vector variance and undefined Spearman cases.
- Top-20 score margin and number of unique scores.
- Rank stability / concentration for candidates with extreme exposure.

Inputs:
    data/splits/cold_start_rebalanced/warm_items.csv
    data/splits/cold_start_rebalanced/cold_test_candidates.csv
    data/graphs/cold_start/normalized_adjacency.npz
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    experiments/results/cold_start_lightgcn/best_model.pt
    experiments/results/cold_start_content_based/user_profiles_warm_only.npy
    experiments/results/cold_start_comparison/diagnostics/candidate_ranking_diagnostics.csv

Outputs:
    experiments/results/cold_start_comparison/diagnostics/
        recommendation_concentration_summary.json
        recommendation_concentration_items.csv
        user_score_variability.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn


N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBEDDING_DIM = 64
N_LAYERS = 3
BATCH_SIZE = 128
TOP_K = [10, 20]

BASE = Path("data/splits/cold_start_rebalanced")
CANDIDATES_FILE = BASE / "cold_test_candidates.csv"
TEST_FILE = BASE / "cold_test_interactions_content.csv"
WARM_ITEMS_FILE = BASE / "warm_items.csv"
GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")
CONTENT_FILE = Path("data/processed/content_embeddings/game_embeddings.npy")
FEATURES_FILE = Path("data/processed/content_embeddings/content_features.csv")
CHECKPOINT = Path("experiments/results/cold_start_lightgcn/best_model.pt")
CB_PROFILES = Path("experiments/results/cold_start_content_based/user_profiles_warm_only.npy")
RANKING_FILE = Path(
    "experiments/results/cold_start_comparison/diagnostics/candidate_ranking_diagnostics.csv"
)
OUT = Path("experiments/results/cold_start_comparison/diagnostics")


def read_ids(path):
    df = pd.read_csv(path, low_memory=False)
    col = next((c for c in ["item_idx", "item_index", "item_id_idx",
                            "game_idx", "game_index"] if c in df), None)
    if col is None:
        raise ValueError(f"No item index column in {path}")
    return np.sort(pd.to_numeric(df[col], errors="raise").astype(int).unique())


def gini(x):
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    x = np.sort(np.maximum(x, 0))
    n = len(x)
    return float((n + 1 - 2 * np.cumsum(x).sum() / x.sum()) / n)


def save_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=4, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class ColdStartContentLightGCN(nn.Module):
    def __init__(self, content, has, warm_mask):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBEDDING_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBEDDING_DIM)
        self.register_buffer("content_embeddings", torch.as_tensor(content, dtype=torch.float32))
        self.register_buffer("content_mask", torch.as_tensor(has, dtype=torch.float32).view(-1, 1))
        self.register_buffer("warm_item_mask", torch.as_tensor(warm_mask, dtype=torch.float32).view(-1, 1))
        self.content_projection = nn.Linear(CONTENT_DIM, EMBEDDING_DIM, bias=False)
        self.content_gate_logit = nn.Parameter(torch.tensor(-2.1972246))
        self.n_layers = N_LAYERS

    def initial_item_embeddings(self):
        projected = self.content_projection(self.content_embeddings) * self.content_mask
        return self.item_embedding.weight * self.warm_item_mask + torch.sigmoid(self.content_gate_logit) * projected

    def compute_embeddings(self, adj):
        all_emb = torch.cat([self.user_embedding.weight, self.initial_item_embeddings()], dim=0)
        layers = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adj, all_emb)
            layers.append(all_emb)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return final[:N_USERS], final[N_USERS:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    required = [CANDIDATES_FILE, WARM_ITEMS_FILE, TEST_FILE, GRAPH_FILE, CONTENT_FILE,
                FEATURES_FILE, CHECKPOINT, CB_PROFILES, RANKING_FILE]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    candidates = read_ids(CANDIDATES_FILE)
    warm_items = read_ids(WARM_ITEMS_FILE)
    test_df = pd.read_csv(TEST_FILE, usecols=["user_idx", "item_idx"])
    test_users = np.sort(test_df.user_idx.unique().astype(np.int64))
    if not np.isin(test_df.item_idx.unique(), candidates).all():
        raise ValueError("Test targets outside cold-test candidate catalog.")
    raw = np.array(np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True)
    features = pd.read_csv(FEATURES_FILE, low_memory=False)
    has = features.has_any_content.astype(bool).to_numpy()
    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    model = ColdStartContentLightGCN(raw, has.astype(np.float32), warm_mask).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    graph = sp.load_npz(GRAPH_FILE).tocoo().astype(np.float32)
    idx = np.vstack([graph.row, graph.col]).astype(np.int64)
    adj = torch.sparse_coo_tensor(
        torch.from_numpy(idx), torch.from_numpy(graph.data),
        size=graph.shape, dtype=torch.float32, device=device
    ).coalesce()

    profiles = np.load(CB_PROFILES).astype(np.float32)
    profile_norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    profiles = profiles / np.maximum(profile_norms, 1e-12)
    cb_item = raw[candidates]
    cb_item /= np.maximum(np.linalg.norm(cb_item, axis=1, keepdims=True), 1e-12)

    with torch.no_grad():
        users_emb, items_emb = model.compute_embeddings(adj)
        candidate_emb = items_emb[torch.as_tensor(candidates, dtype=torch.long, device=device)]
        candidate_norms = torch.linalg.vector_norm(candidate_emb, dim=1).cpu().numpy()
        user_norms = torch.linalg.vector_norm(users_emb, dim=1).cpu().numpy()

    n = len(candidates)
    exposure = {name: np.zeros(n, dtype=np.int64) for name in ["cb10", "cb20", "lg10", "lg20"]}
    rank_sum = {name: np.zeros(n, dtype=np.float64) for name in ["cb", "lg"]}
    user_rows = []
    score_std_values = []
    unique_score_counts = []
    top20_margins = []
    top10_margins = []

    for start in range(0, len(test_users), BATCH_SIZE):
        user_ids = test_users[start:start+BATCH_SIZE]
        u = torch.as_tensor(user_ids, dtype=torch.long, device=device)
        with torch.no_grad():
            lg_scores = (users_emb[u] @ candidate_emb.T).cpu().numpy()
        cb_scores = profiles[user_ids] @ cb_item.T

        for r, user in enumerate(user_ids):
            ls = lg_scores[r]
            cs = cb_scores[r]
            lo = np.lexsort((candidates, -ls))
            co = np.lexsort((candidates, -cs))
            lr = np.empty(n, dtype=np.int32)
            cr = np.empty(n, dtype=np.int32)
            lr[lo] = np.arange(1, n+1)
            cr[co] = np.arange(1, n+1)

            exposure["lg10"][lo[:10]] += 1
            exposure["lg20"][lo[:20]] += 1
            exposure["cb10"][co[:10]] += 1
            exposure["cb20"][co[:20]] += 1
            rank_sum["lg"] += lr
            rank_sum["cb"] += cr

            score_std_values.append(float(np.std(ls)))
            unique_score_counts.append(int(len(np.unique(ls))))
            sorted_scores = np.sort(ls)[::-1]
            top10_margins.append(float(sorted_scores[9] - sorted_scores[10]))
            top20_margins.append(float(sorted_scores[19] - sorted_scores[20]))

            user_rows.append({
                "user_idx": int(user),
                "user_embedding_norm": float(user_norms[user]),
                "lightgcn_score_std": float(np.std(ls)),
                "lightgcn_unique_candidate_scores": int(len(np.unique(ls))),
                "lightgcn_top10_margin": top10_margins[-1],
                "lightgcn_top20_margin": top20_margins[-1],
            })

        done = min(start+BATCH_SIZE, len(test_users))
        if done % 4096 == 0 or done == len(test_users):
            print(f"\rScored users: {done:,}/{len(test_users):,}", end="", flush=True)
    print()

    ranking = pd.read_csv(RANKING_FILE)
    item_df = pd.DataFrame({
        "item_idx": candidates,
        "lightgcn_candidate_embedding_norm": candidate_norms,
        "cb_mean_rank_recomputed": rank_sum["cb"] / len(test_users),
        "lg_mean_rank_recomputed": rank_sum["lg"] / len(test_users),
        "cb_top10_exposure": exposure["cb10"],
        "cb_top20_exposure": exposure["cb20"],
        "lg_top10_exposure": exposure["lg10"],
        "lg_top20_exposure": exposure["lg20"],
    }).merge(
        ranking[["item_idx", "test_target_interactions", "cb_target_hits_at20",
                 "lg_target_hits_at20", "max_cosine_to_warm_item",
                 "mean_top10_warm_similarity"]],
        on="item_idx", how="left", validate="one_to_one"
    )

    def exposure_stats(x):
        x = np.asarray(x, dtype=np.float64)
        total = x.sum()
        shares = x / total if total else np.zeros_like(x)
        return {
            "total_exposures": int(total),
            "items_with_at_least_one_exposure": int((x > 0).sum()),
            "top1_item_exposure_share": float(shares.max()) if total else 0.0,
            "top10_items_exposure_share": float(np.sort(shares)[-10:].sum()) if total else 0.0,
            "hhi": float(np.square(shares).sum()) if total else 0.0,
            "gini": gini(x),
            "max_exposure_count": int(x.max()) if len(x) else 0,
        }

    summary = {
        "audit": "Cold-Start Recommendation Exposure Concentration",
        "checkpoint_epoch": int(ckpt["epoch"]),
        "users_scored": int(len(test_users)),
        "candidate_count": int(n),
        "exposure": {
            "content_based_top10": exposure_stats(exposure["cb10"]),
            "content_based_top20": exposure_stats(exposure["cb20"]),
            "enhanced_top10": exposure_stats(exposure["lg10"]),
            "enhanced_top20": exposure_stats(exposure["lg20"]),
        },
        "enhanced_score_variability": {
            "mean_per_user_score_std": float(np.mean(score_std_values)),
            "median_per_user_score_std": float(np.median(score_std_values)),
            "mean_unique_scores_per_user": float(np.mean(unique_score_counts)),
            "users_with_fewer_than_20_unique_scores": int(np.sum(np.asarray(unique_score_counts) < 20)),
            "mean_top10_score_margin": float(np.mean(top10_margins)),
            "mean_top20_score_margin": float(np.mean(top20_margins)),
            "user_embedding_norm_mean": float(np.mean(user_norms)),
            "user_embedding_norm_std": float(np.std(user_norms)),
        },
        "candidate_embedding_norm": {
            "mean": float(np.mean(candidate_norms)),
            "median": float(np.median(candidate_norms)),
            "min": float(np.min(candidate_norms)),
            "max": float(np.max(candidate_norms)),
        },
        "interpretation_note": (
            "Post-hoc descriptive audit on an already-used test set. "
            "It diagnoses ranking concentration, not causal effects."
        ),
    }

    item_df.to_csv(OUT / "recommendation_concentration_items.csv", index=False)
    pd.DataFrame(user_rows).to_csv(OUT / "user_score_variability.csv", index=False)
    save_json(summary, OUT / "recommendation_concentration_summary.json")

    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print("\nMost exposed Enhanced LightGCN candidates:")
    print(item_df.sort_values("lg_top20_exposure", ascending=False).head(20).to_string(index=False))
    print("\nSaved:", OUT / "recommendation_concentration_summary.json")
    print("Saved:", OUT / "recommendation_concentration_items.csv")
    print("Saved:", OUT / "user_score_variability.csv")


if __name__ == "__main__":
    main()
