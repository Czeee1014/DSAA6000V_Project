#!/usr/bin/env python3
"""
43_audit_personalized_fusion_v2_calibration.py

Post-training calibration audit for Personalized Fusion V2.

This script:
- Loads the exact V2 best checkpoint (no training or parameter updates).
- Rebuilds user semantic profiles from warm_train.csv only.
- Rebuilds the strict cold-start graph.
- Samples warm positive/negative pairs.
- Measures raw CF and semantic score distributions using the trained checkpoint.
- Applies the checkpoint's stored fixed calibration statistics and reports
  calibrated score distributions and pairwise margins.
- Reports gate distribution and its relationship with warm-history length.

Important:
The sampled warm pairs are diagnostic only. Their score distributions do not
directly establish ranking quality on cold items. This script does not load
cold-test interactions and does not modify the checkpoint.

Inputs:
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/warm_items.csv
    data/graphs/cold_start/normalized_adjacency.npz
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    experiments/results/personalized_fusion_v2/best_model.pt

Outputs:
    experiments/results/personalized_fusion_v2/calibration_audit/
        calibration_audit.json
        branch_score_distribution.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------
# Configuration: must match script 41
# ------------------------------------------------------------
N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBED_DIM = 64
N_LAYERS = 3

SAMPLE_PAIRS = 50000
BATCH_SIZE = 8192
SEED = 43

BASE = Path("data/splits/cold_start_rebalanced")
TRAIN_FILE = BASE / "warm_train.csv"
WARM_ITEMS_FILE = BASE / "warm_items.csv"
GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_FILE = Path("data/processed/content_embeddings/game_embeddings.npy")
FEATURES_FILE = Path("data/processed/content_embeddings/content_features.csv")

RESULT_DIR = Path("experiments/results/personalized_fusion_v2")
CHECKPOINT_FILE = RESULT_DIR / "best_model.pt"
OUT_DIR = RESULT_DIR / "calibration_audit"


def section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def read_ids(path):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, low_memory=False)
    col = next((c for c in ["item_idx", "item_index", "item_id_idx",
                            "game_idx", "game_index"] if c in df.columns), None)
    if col is None:
        raise ValueError(f"No item index column in {path}")
    values = pd.to_numeric(df[col], errors="coerce")
    if values.isna().any():
        raise ValueError(f"Invalid item indices in {path}")
    ids = values.astype(np.int64).to_numpy()
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Empty or duplicate item IDs in {path}")
    if ids.min() < 0 or ids.max() >= N_ITEMS:
        raise ValueError(f"Out-of-range item IDs in {path}")
    return np.sort(ids)


def read_train(path):
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int64, "item_idx": np.int64},
    )
    if df.empty or df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError("Warm training data is empty or contains duplicate pairs.")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError("User indices out of range.")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError("Item indices out of range.")
    return df


def build_profiles(train, content, has_content):
    users = train.user_idx.to_numpy(dtype=np.int64)
    items = train.item_idx.to_numpy(dtype=np.int64)
    matrix = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (users, items)),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    if matrix.nnz != len(train):
        raise ValueError("Warm interaction matrix nnz mismatch.")
    matrix.data = has_content[matrix.indices].astype(np.float32)
    matrix.eliminate_zeros()

    sums = matrix @ content
    counts = np.asarray(matrix.sum(axis=1)).reshape(-1)
    profiles = np.zeros((N_USERS, CONTENT_DIM), dtype=np.float32)
    valid = counts > 0
    profiles[valid] = sums[valid] / counts[valid, None]

    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-12
    profiles[nonzero] /= norms[nonzero]
    profiles[~nonzero] = 0.0
    return profiles, valid & nonzero, counts.astype(np.int64)


def make_adjacency(path, device):
    graph = sp.load_npz(path).tocoo().astype(np.float32)
    expected = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)
    if graph.shape != expected:
        raise ValueError(f"Graph shape {graph.shape}, expected {expected}")
    indices = np.vstack([graph.row, graph.col]).astype(np.int64)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(graph.data),
        size=graph.shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()


class CalibratedPersonalizedFusionLightGCN(nn.Module):
    """Architecture copied from script 41 for strict checkpoint compatibility."""

    def __init__(
        self, content, has_content, warm_mask, user_profiles,
        history_features, profile_valid, calibration
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBED_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBED_DIM)

        self.register_buffer("content", torch.as_tensor(content, dtype=torch.float32))
        self.register_buffer(
            "content_mask",
            torch.as_tensor(has_content, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer(
            "warm_mask",
            torch.as_tensor(warm_mask, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer(
            "user_profiles", torch.as_tensor(user_profiles, dtype=torch.float32)
        )
        self.register_buffer(
            "history_features",
            torch.as_tensor(history_features, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer(
            "profile_valid",
            torch.as_tensor(profile_valid, dtype=torch.float32).view(-1, 1)
        )

        self.content_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)
        self.profile_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)
        self.gate_network = nn.Sequential(
            nn.Linear(EMBED_DIM * 2 + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        self.register_buffer(
            "cf_center", torch.tensor(float(calibration["cf_center"]))
        )
        self.register_buffer(
            "cf_scale", torch.tensor(float(calibration["cf_scale"]))
        )
        self.register_buffer(
            "semantic_center", torch.tensor(float(calibration["semantic_center"]))
        )
        self.register_buffer(
            "semantic_scale", torch.tensor(float(calibration["semantic_scale"]))
        )

    def propagate(self, adjacency):
        projected = self.content_projection(self.content) * self.content_mask
        initial_items = self.item_embedding.weight * self.warm_mask + projected
        x = torch.cat([self.user_embedding.weight, initial_items], dim=0)
        layers = [x]
        for _ in range(N_LAYERS):
            x = torch.sparse.mm(adjacency, x)
            layers.append(x)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return final[:N_USERS], final[N_USERS:]

    def gates(self, user_emb):
        projected_profile = self.profile_projection(self.user_profiles)
        gate_input = torch.cat([
            user_emb,
            projected_profile,
            self.history_features,
            self.profile_valid,
        ], dim=1)
        return torch.sigmoid(self.gate_network(gate_input)).squeeze(-1)


def sample_pairs(train, warm_items, positive_map, rng, n):
    users = train.user_idx.to_numpy(dtype=np.int64)
    positives = train.item_idx.to_numpy(dtype=np.int64)
    selected = rng.integers(0, len(train), size=n)
    sampled_users = users[selected]
    pos_items = positives[selected]
    neg_items = np.empty(n, dtype=np.int64)

    for j, user in enumerate(sampled_users):
        positives_u = positive_map[int(user)]
        for _ in range(100):
            candidate = int(warm_items[rng.integers(0, len(warm_items))])
            if candidate not in positives_u:
                neg_items[j] = candidate
                break
        else:
            allowed = np.setdiff1d(
                warm_items, np.fromiter(positives_u, dtype=np.int64)
            )
            if len(allowed) == 0:
                raise RuntimeError(f"No negative warm item for user {user}")
            neg_items[j] = int(rng.choice(allowed))
    return sampled_users, pos_items, neg_items


def describe(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "min": float(np.min(x)),
        "p10": float(np.quantile(x, 0.10)),
        "median": float(np.median(x)),
        "p90": float(np.quantile(x, 0.90)),
        "max": float(np.max(x)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        TRAIN_FILE, WARM_ITEMS_FILE, GRAPH_FILE, CONTENT_FILE,
        FEATURES_FILE, CHECKPOINT_FILE,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    section("LOADING WARM-ONLY INPUTS")
    train = read_train(TRAIN_FILE)
    warm_items = read_ids(WARM_ITEMS_FILE)
    content = np.array(
        np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True
    )
    features = pd.read_csv(FEATURES_FILE, low_memory=False)

    if content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content shape: {content.shape}")
    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Unexpected content feature schema.")
    if not np.array_equal(
        pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)
    ):
        raise ValueError("Content feature rows are not aligned with item_idx.")

    has_content = features.has_any_content.astype(bool).to_numpy()
    if not np.array_equal(has_content, np.linalg.norm(content, axis=1) > 1e-12):
        raise ValueError("Content flags disagree with embedding rows.")

    profiles, profile_valid, history_counts = build_profiles(
        train, content, has_content
    )
    history_features = np.log1p(history_counts.astype(np.float32))
    history_features /= max(float(history_features.max()), 1.0)

    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    print("Warm interactions:", f"{len(train):,}")
    print("Warm items:", len(warm_items))
    print("Users with valid semantic profiles:", int(profile_valid.sum()))

    section("LOADING V2 BEST CHECKPOINT")
    checkpoint = torch.load(
        CHECKPOINT_FILE, map_location=device, weights_only=False
    )
    calibration = checkpoint.get("config", {}).get("calibration")
    if calibration is None:
        raise ValueError("Checkpoint does not contain calibration configuration.")

    model = CalibratedPersonalizedFusionLightGCN(
        content,
        has_content.astype(np.float32),
        warm_mask,
        profiles,
        history_features,
        profile_valid.astype(np.float32),
        calibration,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    adjacency = make_adjacency(GRAPH_FILE, device)
    with torch.no_grad():
        user_emb, item_emb = model.propagate(adjacency)
        gates = model.gates(user_emb).cpu().numpy()

    section("SAMPLING WARM POSITIVE/NEGATIVE PAIRS")
    positive_map = {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in train.groupby("user_idx", sort=False)
    }
    rng = np.random.default_rng(SEED)
    u_np, p_np, n_np = sample_pairs(
        train, warm_items, positive_map, rng, SAMPLE_PAIRS
    )

    collected = {
        "cf_positive_raw": [],
        "cf_negative_raw": [],
        "semantic_positive_raw": [],
        "semantic_negative_raw": [],
    }

    with torch.no_grad():
        for start in range(0, SAMPLE_PAIRS, BATCH_SIZE):
            end = min(start + BATCH_SIZE, SAMPLE_PAIRS)
            u = torch.as_tensor(u_np[start:end], dtype=torch.long, device=device)
            p = torch.as_tensor(p_np[start:end], dtype=torch.long, device=device)
            n = torch.as_tensor(n_np[start:end], dtype=torch.long, device=device)

            cf_p = (user_emb[u] * item_emb[p]).sum(dim=1)
            cf_n = (user_emb[u] * item_emb[n]).sum(dim=1)

            semantic_user = F.normalize(
                model.user_profiles[u], dim=1, eps=1e-12
            )
            semantic_p = F.normalize(model.content[p], dim=1, eps=1e-12)
            semantic_n = F.normalize(model.content[n], dim=1, eps=1e-12)

            sem_p = (semantic_user * semantic_p).sum(dim=1)
            sem_n = (semantic_user * semantic_n).sum(dim=1)

            collected["cf_positive_raw"].append(cf_p.cpu().numpy())
            collected["cf_negative_raw"].append(cf_n.cpu().numpy())
            collected["semantic_positive_raw"].append(sem_p.cpu().numpy())
            collected["semantic_negative_raw"].append(sem_n.cpu().numpy())

    arrays = {k: np.concatenate(v) for k, v in collected.items()}

    cf_scale = float(model.cf_scale.cpu())
    cf_center = float(model.cf_center.cpu())
    sem_scale = float(model.semantic_scale.cpu())
    sem_center = float(model.semantic_center.cpu())

    arrays["cf_positive_calibrated"] = (
        arrays["cf_positive_raw"] - cf_center
    ) / cf_scale
    arrays["cf_negative_calibrated"] = (
        arrays["cf_negative_raw"] - cf_center
    ) / cf_scale
    arrays["semantic_positive_calibrated"] = (
        arrays["semantic_positive_raw"] - sem_center
    ) / sem_scale
    arrays["semantic_negative_calibrated"] = (
        arrays["semantic_negative_raw"] - sem_center
    ) / sem_scale

    rows = []
    for name, values in arrays.items():
        rows.append({"score": name, **describe(values)})

    margins = {
        "cf_raw": float(np.mean(
            arrays["cf_positive_raw"] - arrays["cf_negative_raw"]
        )),
        "semantic_raw": float(np.mean(
            arrays["semantic_positive_raw"] - arrays["semantic_negative_raw"]
        )),
        "cf_calibrated": float(np.mean(
            arrays["cf_positive_calibrated"] - arrays["cf_negative_calibrated"]
        )),
        "semantic_calibrated": float(np.mean(
            arrays["semantic_positive_calibrated"] - arrays["semantic_negative_calibrated"]
        )),
    }

    win_rates = {
        "cf_raw": float(np.mean(
            arrays["cf_positive_raw"] > arrays["cf_negative_raw"]
        )),
        "semantic_raw": float(np.mean(
            arrays["semantic_positive_raw"] > arrays["semantic_negative_raw"]
        )),
    }

    history_corr = float(np.corrcoef(
        gates, history_counts.astype(np.float64)
    )[0, 1])
    profile_norms = np.linalg.norm(profiles, axis=1)
    profile_corr = float(np.corrcoef(gates, profile_norms)[0, 1])

    report = {
        "audit": "Personalized Fusion V2 Post-Training Calibration Audit",
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_ndcg20": float(checkpoint["best_ndcg20"]),
        "sampled_warm_pairs": int(SAMPLE_PAIRS),
        "stored_calibration": calibration,
        "post_training_raw_score_distributions": {
            name: describe(values)
            for name, values in arrays.items()
            if name.endswith("_raw")
        },
        "post_training_calibrated_score_distributions": {
            name: describe(values)
            for name, values in arrays.items()
            if name.endswith("_calibrated")
        },
        "positive_negative_margins": margins,
        "warm_pairwise_win_rates": win_rates,
        "gate": {
            "mean": float(gates.mean()),
            "std": float(gates.std()),
            "p10": float(np.quantile(gates, 0.10)),
            "median": float(np.quantile(gates, 0.50)),
            "p90": float(np.quantile(gates, 0.90)),
            "correlation_with_warm_history_count": history_corr,
            "correlation_with_profile_norm": profile_corr,
        },
        "interpretation_note": (
            "This is a post-training diagnostic on sampled warm BPR pairs. "
            "It does not measure cold-item ranking quality or establish causality."
        ),
    }

    (OUT_DIR / "calibration_audit.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(
        OUT_DIR / "branch_score_distribution.csv", index=False
    )

    section("POST-TRAINING CALIBRATION AUDIT")
    print(json.dumps(report, indent=4, ensure_ascii=False))
    print("\nSaved:", OUT_DIR / "calibration_audit.json")
    print("Saved:", OUT_DIR / "branch_score_distribution.csv")


if __name__ == "__main__":
    main()
