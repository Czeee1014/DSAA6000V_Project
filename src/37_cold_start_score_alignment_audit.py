#!/usr/bin/env python3
"""
37_cold_start_score_alignment_audit.py

Post-hoc score-space and ranking diagnostic for the fixed Strict Item
Cold-Start test comparison.

It compares Content-Based and Content-Enhanced LightGCN for the same test
users and the same 890 cold-test candidates:
- per-user Spearman correlation between the two score vectors;
- Top-10 / Top-20 overlap between model rankings;
- candidate-level average rank and Top-K exposure;
- candidate-level test-target interaction counts and hit counts;
- descriptive correlation between item popularity and model rank/exposure.

This is an exploratory diagnostic on an already-inspected test set. It must
not be used to tune a model and then claim the same test set is untouched.

Inputs:
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/cold_test_interactions_content.csv
    data/splits/cold_start_rebalanced/cold_test_candidates.csv
    data/graphs/cold_start/normalized_adjacency.npz
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    experiments/results/cold_start_lightgcn/best_model.pt
    experiments/results/cold_start_content_based/user_profiles_warm_only.npy
    experiments/results/cold_start_comparison/diagnostics/semantic_item_level.csv

Outputs:
    experiments/results/cold_start_comparison/diagnostics/
        score_alignment_summary.json
        per_user_score_alignment.csv
        candidate_ranking_diagnostics.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.stats import rankdata, spearmanr


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBEDDING_DIM = 64
N_LAYERS = 3
BATCH_SIZE = 128
TOP_K = [10, 20]

BASE = Path("data/splits/cold_start_rebalanced")
WARM_TRAIN = BASE / "warm_train.csv"
TEST_FILE = BASE / "cold_test_interactions_content.csv"
CANDIDATES_FILE = BASE / "cold_test_candidates.csv"
GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_FILE = CONTENT_DIR / "game_embeddings.npy"
FEATURES_FILE = CONTENT_DIR / "content_features.csv"

CHECKPOINT = Path("experiments/results/cold_start_lightgcn/best_model.pt")
CB_PROFILES = Path("experiments/results/cold_start_content_based/user_profiles_warm_only.npy")
SEMANTIC_ITEMS = Path(
    "experiments/results/cold_start_comparison/diagnostics/semantic_item_level.csv"
)
OUT = Path("experiments/results/cold_start_comparison/diagnostics")


def section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def save_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=4, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_ids(path):
    df = pd.read_csv(path, low_memory=False)
    col = next((c for c in ["item_idx", "item_index", "item_id_idx",
                            "game_idx", "game_index"] if c in df), None)
    if col is None:
        raise ValueError(f"No item_idx column in {path}")
    x = pd.to_numeric(df[col], errors="coerce")
    if x.isna().any():
        raise ValueError(f"Invalid IDs in {path}")
    ids = x.astype(np.int64).to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {path}")
    return np.sort(ids)


class ColdStartContentLightGCN(nn.Module):
    def __init__(self, content, has_content, warm_mask):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBEDDING_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBEDDING_DIM)
        self.register_buffer("content_embeddings", torch.as_tensor(content, dtype=torch.float32))
        self.register_buffer("content_mask", torch.as_tensor(has_content, dtype=torch.float32).view(-1, 1))
        self.register_buffer("warm_item_mask", torch.as_tensor(warm_mask, dtype=torch.float32).view(-1, 1))
        self.content_projection = nn.Linear(CONTENT_DIM, EMBEDDING_DIM, bias=False)
        self.content_gate_logit = nn.Parameter(torch.tensor(-2.1972246))
        self.n_layers = N_LAYERS

    def initial_item_embeddings(self):
        projected = self.content_projection(self.content_embeddings) * self.content_mask
        collaborative = self.item_embedding.weight * self.warm_item_mask
        return collaborative + torch.sigmoid(self.content_gate_logit) * projected

    def compute_embeddings(self, adjacency):
        all_emb = torch.cat([self.user_embedding.weight, self.initial_item_embeddings()], dim=0)
        layers = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            layers.append(all_emb)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return final[:N_USERS], final[N_USERS:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    required = [WARM_TRAIN, TEST_FILE, CANDIDATES_FILE, GRAPH_FILE,
                CONTENT_FILE, FEATURES_FILE, CHECKPOINT, CB_PROFILES]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n" + "\n".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    section("LOADING FIXED COLD-START TEST PROTOCOL")
    train = pd.read_csv(WARM_TRAIN, usecols=["user_idx", "item_idx"])
    test = pd.read_csv(TEST_FILE, usecols=["user_idx", "item_idx"])
    candidates = load_ids(CANDIDATES_FILE)
    users = np.sort(test.user_idx.unique().astype(np.int64))
    truth = {int(u): set(g.item_idx.astype(int)) for u, g in test.groupby("user_idx", sort=False)}
    if not np.isin(test.item_idx.unique(), candidates).all():
        raise ValueError("Test targets outside cold-test candidates.")
    print("Users:", len(users), "| Candidates:", len(candidates), "| Test interactions:", len(test))

    section("LOADING CONTENT AND CHECKPOINT")
    raw_content = np.array(np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True)
    features = pd.read_csv(FEATURES_FILE, low_memory=False)
    if raw_content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content shape: {raw_content.shape}")
    if not np.array_equal(pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)):
        raise ValueError("Content rows are not item_idx-aligned.")
    has = features.has_any_content.astype(bool).to_numpy()
    warm_items = load_ids(BASE / "warm_items.csv")
    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    try:
        ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(CHECKPOINT, map_location=device)
    model = ColdStartContentLightGCN(raw_content, has.astype(np.float32), warm_mask).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    graph = sp.load_npz(GRAPH_FILE).tocoo().astype(np.float32)
    indices = np.vstack([graph.row, graph.col]).astype(np.int64)
    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(graph.data),
        size=graph.shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    profiles = np.load(CB_PROFILES).astype(np.float32)
    if profiles.shape != (N_USERS, CONTENT_DIM):
        raise ValueError(f"Unexpected warm-only profile shape: {profiles.shape}")

    section("COMPUTING MODEL SCORES")
    with torch.no_grad():
        user_emb, item_emb = model.compute_embeddings(adjacency)
        cand_t = torch.as_tensor(candidates, dtype=torch.long, device=device)
        enhanced_item = item_emb[cand_t].detach().cpu().numpy()

    cb_item = raw_content[candidates]
    cb_norm = np.linalg.norm(cb_item, axis=1, keepdims=True)
    cb_item = cb_item / np.maximum(cb_norm, 1e-12)
    cb_profile_norm = np.linalg.norm(profiles, axis=1, keepdims=True)
    cb_profiles = profiles / np.maximum(cb_profile_norm, 1e-12)

    user_rows = []
    candidate_rank_sum_cb = np.zeros(len(candidates), dtype=np.float64)
    candidate_rank_sum_lg = np.zeros(len(candidates), dtype=np.float64)
    candidate_top10_cb = np.zeros(len(candidates), dtype=np.int64)
    candidate_top10_lg = np.zeros(len(candidates), dtype=np.int64)
    candidate_top20_cb = np.zeros(len(candidates), dtype=np.int64)
    candidate_top20_lg = np.zeros(len(candidates), dtype=np.int64)
    candidate_target_interactions = np.zeros(len(candidates), dtype=np.int64)
    candidate_target_users = np.zeros(len(candidates), dtype=np.int64)
    candidate_hits10_cb = np.zeros(len(candidates), dtype=np.int64)
    candidate_hits10_lg = np.zeros(len(candidates), dtype=np.int64)
    candidate_hits20_cb = np.zeros(len(candidates), dtype=np.int64)
    candidate_hits20_lg = np.zeros(len(candidates), dtype=np.int64)

    profile_valid = cb_profile_norm[:, 0] > 1e-12
    corr_values, top10_overlap, top20_overlap = [], [], []
    valid_profile_corr = []

    for start in range(0, len(users), BATCH_SIZE):
        batch_users = users[start:start+BATCH_SIZE]
        u_t = torch.as_tensor(batch_users, dtype=torch.long, device=device)
        with torch.no_grad():
            lg_scores = (user_emb[u_t] @ torch.as_tensor(enhanced_item.T, dtype=torch.float32, device=device)).cpu().numpy()
        cb_scores = cb_profiles[batch_users] @ cb_item.T

        for r, user in enumerate(batch_users):
            cs = cb_scores[r]
            ls = lg_scores[r]
            # Deterministic score-descending, item_idx-ascending ranking.
            cb_order = np.lexsort((candidates, -cs))
            lg_order = np.lexsort((candidates, -ls))
            cb_rank = np.empty(len(candidates), dtype=np.int32)
            lg_rank = np.empty(len(candidates), dtype=np.int32)
            cb_rank[cb_order] = np.arange(1, len(candidates)+1)
            lg_rank[lg_order] = np.arange(1, len(candidates)+1)

            rho = float(spearmanr(cs, ls).statistic)
            if np.isfinite(rho):
                corr_values.append(rho)
                if profile_valid[user]:
                    valid_profile_corr.append(rho)

            cb10, lg10 = set(cb_order[:10]), set(lg_order[:10])
            cb20, lg20 = set(cb_order[:20]), set(lg_order[:20])
            top10_overlap.append(len(cb10 & lg10) / 10.0)
            top20_overlap.append(len(cb20 & lg20) / 20.0)

            candidate_rank_sum_cb += cb_rank
            candidate_rank_sum_lg += lg_rank
            candidate_top10_cb[cb_order[:10]] += 1
            candidate_top10_lg[lg_order[:10]] += 1
            candidate_top20_cb[cb_order[:20]] += 1
            candidate_top20_lg[lg_order[:20]] += 1

            targets = truth[int(user)]
            target_positions = np.searchsorted(candidates, np.asarray(sorted(targets), dtype=np.int64))
            if len(target_positions):
                candidate_target_interactions[target_positions] += 1
                candidate_target_users[target_positions] += 1
                candidate_hits10_cb[target_positions] += (cb_rank[target_positions] <= 10)
                candidate_hits10_lg[target_positions] += (lg_rank[target_positions] <= 10)
                candidate_hits20_cb[target_positions] += (cb_rank[target_positions] <= 20)
                candidate_hits20_lg[target_positions] += (lg_rank[target_positions] <= 20)

            user_rows.append({
                "user_idx": int(user),
                "valid_content_profile": bool(profile_valid[user]),
                "spearman_score_correlation": rho,
                "top10_overlap_fraction": len(cb10 & lg10) / 10.0,
                "top20_overlap_fraction": len(cb20 & lg20) / 20.0,
                "cb_mean_target_rank": float(np.mean([cb_rank[np.searchsorted(candidates, x)] for x in targets])),
                "lg_mean_target_rank": float(np.mean([lg_rank[np.searchsorted(candidates, x)] for x in targets])),
            })

        done = min(start+BATCH_SIZE, len(users))
        print(f"\rProcessed users: {done:,}/{len(users):,}", end="", flush=True)
    print()

    section("AGGREGATING CANDIDATE-LEVEL DIAGNOSTICS")
    cand_df = pd.DataFrame({
        "item_idx": candidates,
        "test_target_interactions": candidate_target_interactions,
        "test_target_users": candidate_target_users,
        "cb_mean_rank": candidate_rank_sum_cb / len(users),
        "lg_mean_rank": candidate_rank_sum_lg / len(users),
        "cb_top10_exposure": candidate_top10_cb,
        "lg_top10_exposure": candidate_top10_lg,
        "cb_top20_exposure": candidate_top20_cb,
        "lg_top20_exposure": candidate_top20_lg,
        "cb_target_hits_at10": candidate_hits10_cb,
        "lg_target_hits_at10": candidate_hits10_lg,
        "cb_target_hits_at20": candidate_hits20_cb,
        "lg_target_hits_at20": candidate_hits20_lg,
    })
    cand_df["cb_top20_hit_rate_per_target"] = (
        cand_df.cb_target_hits_at20 / cand_df.test_target_interactions.replace(0, np.nan)
    )
    cand_df["lg_top20_hit_rate_per_target"] = (
        cand_df.lg_target_hits_at20 / cand_df.test_target_interactions.replace(0, np.nan)
    )

    if SEMANTIC_ITEMS.exists():
        sem = pd.read_csv(SEMANTIC_ITEMS)
        sem = sem[sem.split == "test"]
        cand_df = cand_df.merge(sem, on="item_idx", how="left", validate="one_to_one")

    per_user = pd.DataFrame(user_rows)
    summary = {
        "audit": "Cold-Start Score-Space Alignment Audit",
        "checkpoint_epoch": int(ckpt["epoch"]),
        "users": int(len(users)),
        "candidates": int(len(candidates)),
        "mean_per_user_spearman_score_correlation": float(np.nanmean(corr_values)),
        "median_per_user_spearman_score_correlation": float(np.nanmedian(corr_values)),
        "mean_spearman_for_valid_content_profiles": float(np.nanmean(valid_profile_corr)),
        "mean_top10_overlap_fraction": float(np.mean(top10_overlap)),
        "mean_top20_overlap_fraction": float(np.mean(top20_overlap)),
        "candidate_rank_correlation_cb_vs_lg": float(cand_df[["cb_mean_rank", "lg_mean_rank"]].corr(method="spearman").iloc[0,1]),
        "candidate_top20_exposure_correlation_cb_vs_lg": float(cand_df[["cb_top20_exposure", "lg_top20_exposure"]].corr(method="spearman").iloc[0,1]),
        "cb_top20_hits_total": int(candidate_hits20_cb.sum()),
        "lg_top20_hits_total": int(candidate_hits20_lg.sum()),
        "interpretation_note": (
            "Descriptive score/ranking alignment analysis on the already-used test set. "
            "Do not tune a model on these results and claim this test set is untouched."
        ),
    }

    per_user.to_csv(OUT / "per_user_score_alignment.csv", index=False)
    cand_df.to_csv(OUT / "candidate_ranking_diagnostics.csv", index=False)
    (OUT / "score_alignment_summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print("\nTop 15 candidates where Content-Based and Enhanced differ most in mean rank:")
    cand_df["mean_rank_gap_abs"] = (cand_df.cb_mean_rank - cand_df.lg_mean_rank).abs()
    print(cand_df.sort_values("mean_rank_gap_abs", ascending=False).head(15).to_string(index=False))
    print("\nSaved:", OUT / "score_alignment_summary.json")
    print("Saved:", OUT / "per_user_score_alignment.csv")
    print("Saved:", OUT / "candidate_ranking_diagnostics.csv")


if __name__ == "__main__":
    main()
