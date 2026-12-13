#!/usr/bin/env python3
"""
47_train_personalized_fusion_v2_4_exact_control.py

Controlled experiment isolating the single-model-instance calibration fix.

V2.4 is the exact-schedule controlled experiment isolating same-instance calibration:
- 409,600 sampled warm BPR pairs per epoch;
- one optimizer update per epoch after gradient accumulation;
- same batch size (4,096), learning rate (3e-4), optimizer, model dimensions,
  gate inputs, fixed calibration strategy, and validation protocol.

The only intended methodological change from V2 is:
- initialize one model instance;
- estimate calibration using that exact instance;
- set calibration buffers on the same instance;
- train that same instance without reinitializing embeddings.

Unlike V2.1, calibration is NOT refreshed every epoch.
Unlike V2.1, this script does NOT reduce training to only 16,384 pairs/epoch.

Strict protocol:
- Train only on warm_train.csv.
- Negative items are sampled from warm items not observed by that user.
- Select checkpoints using cold_validation_interactions_content.csv.
- Rank only cold_validation_candidates.csv.
- This script does not load cold-test interactions or candidates.

IMPORTANT:
The existing cold-test set has already been used in exploratory analyses.
Do not use it for model selection or claim a later result is untouched.

Outputs:
    experiments/results/personalized_fusion_v2_4_exact_control/
        best_model.pt
        last_checkpoint.pt
        training_history.csv
        validation_results.json
        summary.json
        config.json
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Configuration: preserve V2 training exposure
# ============================================================

SEED = 42
N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBED_DIM = 64
N_LAYERS = 3

BATCH_SIZE = 4096
SAMPLES_PER_EPOCH = 409600
MAX_EPOCHS = 40
PATIENCE = 10
MIN_DELTA = 1e-4

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-6
BPR_REG = 1e-6
GRAD_CLIP = 5.0
GATE_HIDDEN = 64

CALIBRATION_PAIRS = 50000
NEGATIVE_SEED = SEED + 1

TOP_K = [10, 20]
EVAL_BATCH_SIZE = 128

BASE = Path("data/splits/cold_start_rebalanced")
TRAIN_FILE = BASE / "warm_train.csv"
VAL_FILE = BASE / "cold_validation_interactions_content.csv"
WARM_ITEMS_FILE = BASE / "warm_items.csv"
COLD_VAL_ITEMS_FILE = BASE / "cold_validation_items.csv"
VAL_CANDIDATES_FILE = BASE / "cold_validation_candidates.csv"
GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_FILE = Path("data/processed/content_embeddings/game_embeddings.npy")
FEATURES_FILE = Path("data/processed/content_embeddings/content_features.csv")

OUT = Path("experiments/results/personalized_fusion_v2_4_exact_control")


# ============================================================
# 2. Utilities
# ============================================================

def section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=4, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_torch_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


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
        raise ValueError(f"Invalid item IDs in {path}")
    ids = values.astype(np.int64).to_numpy()
    if len(ids) == 0 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Empty or duplicate item IDs in {path}")
    if ids.min() < 0 or ids.max() >= N_ITEMS:
        raise ValueError(f"Out-of-range item IDs in {path}")
    return np.sort(ids)


def read_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int64, "item_idx": np.int64},
    )
    if df.empty or df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Empty or duplicate interactions: {name}")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"User index out of range: {name}")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"Item index out of range: {name}")
    return df


def normalize_rows(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float32)
    valid = norms[:, 0] > 1e-12
    out[valid] = x[valid] / norms[valid]
    return out, valid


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
    profiles, nonzero = normalize_rows(profiles)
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


def make_truth(frame):
    truth = {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in frame.groupby("user_idx", sort=False)
    }
    return truth, np.asarray(sorted(truth), dtype=np.int64)


def make_positive_map(train):
    return {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in train.groupby("user_idx", sort=False)
    }


# ============================================================
# 3. Model: same V2 architecture and gate inputs
# ============================================================

class CalibratedPersonalizedFusionLightGCN(nn.Module):
    def __init__(
        self, content, has_content, warm_mask, user_profiles,
        history_features, profile_valid
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBED_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBED_DIM)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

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
            "user_profiles",
            torch.as_tensor(user_profiles, dtype=torch.float32)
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
            nn.Linear(EMBED_DIM * 2 + 2, GATE_HIDDEN),
            nn.ReLU(),
            nn.Linear(GATE_HIDDEN, 1),
        )
        nn.init.xavier_uniform_(self.gate_network[0].weight)
        nn.init.zeros_(self.gate_network[0].bias)
        nn.init.xavier_uniform_(self.gate_network[2].weight)
        nn.init.zeros_(self.gate_network[2].bias)

        # Calibration buffers are set after estimating statistics from THIS model.
        self.register_buffer("cf_center", torch.tensor(0.0))
        self.register_buffer("cf_scale", torch.tensor(1.0))
        self.register_buffer("semantic_center", torch.tensor(0.0))
        self.register_buffer("semantic_scale", torch.tensor(1.0))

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
        profile_projected = self.profile_projection(self.user_profiles)
        gate_input = torch.cat([
            user_emb,
            profile_projected,
            self.history_features,
            self.profile_valid,
        ], dim=1)
        return torch.sigmoid(self.gate_network(gate_input)).squeeze(-1)

    def set_calibration(self, calibration):
        self.cf_center.fill_(calibration["cf_center"])
        self.cf_scale.fill_(calibration["cf_scale"])
        self.semantic_center.fill_(calibration["semantic_center"])
        self.semantic_scale.fill_(calibration["semantic_scale"])

    def pair_scores(self, users, items, user_emb, item_emb):
        cf_raw = (user_emb[users] * item_emb[items]).sum(dim=1)
        profile = F.normalize(self.user_profiles[users], dim=1, eps=1e-12)
        content = F.normalize(self.content[items], dim=1, eps=1e-12)
        semantic_raw = (profile * content).sum(dim=1)

        cf = (cf_raw - self.cf_center) / self.cf_scale
        semantic = (semantic_raw - self.semantic_center) / self.semantic_scale
        gate = self.gates(user_emb)[users]
        return gate * cf + (1.0 - gate) * semantic

    def candidate_scores(self, users, candidates, user_emb, item_emb):
        candidate_t = torch.as_tensor(
            candidates, dtype=torch.long, device=user_emb.device
        )
        cf_raw = user_emb[users] @ item_emb[candidate_t].T
        profile = F.normalize(self.user_profiles[users], dim=1, eps=1e-12)
        content = F.normalize(self.content[candidate_t], dim=1, eps=1e-12)
        semantic_raw = profile @ content.T

        cf = (cf_raw - self.cf_center) / self.cf_scale
        semantic = (semantic_raw - self.semantic_center) / self.semantic_scale
        gate = self.gates(user_emb)[users].unsqueeze(1)
        return gate * cf + (1.0 - gate) * semantic


# ============================================================
# 4. Pair sampling and one-time calibration
# ============================================================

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


@torch.no_grad()
def estimate_calibration(model, adjacency, pairs, device):
    """Estimate fixed warm-pair score mean/std from the exact model instance."""
    model.eval()
    user_emb, item_emb = model.propagate(adjacency)
    u_np, p_np, n_np = pairs
    cf_values, semantic_values = [], []

    for start in range(0, len(u_np), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(u_np))
        u = torch.as_tensor(u_np[start:end], dtype=torch.long, device=device)
        p = torch.as_tensor(p_np[start:end], dtype=torch.long, device=device)
        n = torch.as_tensor(n_np[start:end], dtype=torch.long, device=device)

        cf_p = (user_emb[u] * item_emb[p]).sum(dim=1)
        cf_n = (user_emb[u] * item_emb[n]).sum(dim=1)

        profile = F.normalize(model.user_profiles[u], dim=1, eps=1e-12)
        sem_p = (profile * F.normalize(model.content[p], dim=1, eps=1e-12)).sum(dim=1)
        sem_n = (profile * F.normalize(model.content[n], dim=1, eps=1e-12)).sum(dim=1)

        cf_values.extend([cf_p.cpu().numpy(), cf_n.cpu().numpy()])
        semantic_values.extend([sem_p.cpu().numpy(), sem_n.cpu().numpy()])

    cf = np.concatenate(cf_values)
    semantic = np.concatenate(semantic_values)
    return {
        "cf_center": float(cf.mean()),
        "cf_scale": float(max(cf.std(), 1e-6)),
        "semantic_center": float(semantic.mean()),
        "semantic_scale": float(max(semantic.std(), 1e-6)),
        "sampled_pairs": int(len(u_np)),
        "method": "fixed pooled warm positive/negative mean-std from same initialized model instance",
    }


# ============================================================
# 5. Validation
# ============================================================

@torch.no_grad()
def evaluate(model, adjacency, candidates, truth, eval_users, device):
    model.eval()
    user_emb, item_emb = model.propagate(adjacency)
    gate_all = model.gates(user_emb)
    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    candidate_set = set(candidates.tolist())

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(batch, dtype=torch.long, device=device)
        scores = model.candidate_scores(
            users_t, candidates, user_emb, item_emb
        ).cpu().numpy()

        for row, user in enumerate(batch):
            targets = truth[int(user)]
            if not targets.issubset(candidate_set):
                raise ValueError(f"Validation target outside candidates: {user}")
            ranked = candidates[np.lexsort((candidates, -scores[row]))]
            for k in TOP_K:
                hits = [int(item in targets) for item in ranked[:k]]
                recalls[k].append(sum(hits) / len(targets))
                dcg = sum(hit / np.log2(r + 2) for r, hit in enumerate(hits))
                ideal = min(len(targets), k)
                idcg = sum(1.0 / np.log2(r + 2) for r in range(ideal))
                ndcgs[k].append(dcg / idcg if idcg else 0.0)

    eval_gates = gate_all[eval_users]
    result = {
        "users_evaluated": int(len(eval_users)),
        "validation_interactions": int(sum(len(truth[int(u)]) for u in eval_users)),
        "cold_validation_candidates": int(len(candidates)),
        "gate_mean": float(eval_gates.mean().cpu()),
        "gate_std": float(eval_gates.std(unbiased=False).cpu()),
        "gate_p10": float(torch.quantile(eval_gates, .10).cpu()),
        "gate_p50": float(torch.quantile(eval_gates, .50).cpu()),
        "gate_p90": float(torch.quantile(eval_gates, .90).cpu()),
    }
    for k in TOP_K:
        result[f"Recall@{k}"] = float(np.mean(recalls[k]))
        result[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))
    return result


# ============================================================
# 6. V2-style gradient accumulation: 409,600 pairs, one update
# ============================================================

def train_one_epoch(model, adjacency, optimizer, train, warm_items,
                    positive_map, rng, device):
    """
    Match script 41's V2 schedule exactly:
    - one graph propagation per epoch;
    - 409,600 sampled warm BPR pairs;
    - 100 micro-batches of 4,096;
    - accumulate gradients and perform one optimizer update.
    """
    model.train()
    user_emb, item_emb = model.propagate(adjacency)

    u_np, p_np, n_np = sample_pairs(
        train, warm_items, positive_map, rng, SAMPLES_PER_EPOCH
    )

    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_samples = 0
    n_batches = int(np.ceil(SAMPLES_PER_EPOCH / BATCH_SIZE))

    for batch_idx, start in enumerate(range(0, SAMPLES_PER_EPOCH, BATCH_SIZE)):
        end = min(start + BATCH_SIZE, SAMPLES_PER_EPOCH)
        u = torch.as_tensor(u_np[start:end], dtype=torch.long, device=device)
        p = torch.as_tensor(p_np[start:end], dtype=torch.long, device=device)
        n = torch.as_tensor(n_np[start:end], dtype=torch.long, device=device)

        pos_score = model.pair_scores(u, p, user_emb, item_emb)
        neg_score = model.pair_scores(u, n, user_emb, item_emb)
        pair_loss = -F.logsigmoid(pos_score - neg_score).mean()

        reg = (
            user_emb[u].pow(2).sum(dim=1).mean()
            + item_emb[p].pow(2).sum(dim=1).mean()
            + item_emb[n].pow(2).sum(dim=1).mean()
        )
        loss = pair_loss + BPR_REG * reg

        scaled_loss = loss * (len(u) / SAMPLES_PER_EPOCH)
        retain_graph = batch_idx < n_batches - 1
        scaled_loss.backward(retain_graph=retain_graph)

        total_loss += float(loss.detach().cpu()) * len(u)
        total_samples += len(u)

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
    optimizer.step()
    return total_loss / max(total_samples, 1), total_samples


# ============================================================
# 7. Main
# ============================================================

def main():
    seed_everything(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    section("LOADING WARM TRAIN AND COLD VALIDATION")
    train = read_interactions(TRAIN_FILE, "warm_train")
    val = read_interactions(VAL_FILE, "cold validation")
    warm_items = read_ids(WARM_ITEMS_FILE)
    cold_val_items = read_ids(COLD_VAL_ITEMS_FILE)
    candidates = read_ids(VAL_CANDIDATES_FILE)

    if not np.isin(train.item_idx.unique(), warm_items).all():
        raise ValueError("Warm training contains non-warm items.")
    if np.intersect1d(warm_items, cold_val_items).size:
        raise ValueError("Warm and cold-validation partitions overlap.")
    if not np.isin(candidates, cold_val_items).all():
        raise ValueError("Validation candidates outside cold-validation partition.")
    if not np.isin(val.item_idx.unique(), candidates).all():
        raise ValueError("Validation targets outside candidate catalog.")

    content = np.array(
        np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True
    )
    features = pd.read_csv(FEATURES_FILE, low_memory=False)
    if content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content shape: {content.shape}")
    if not np.array_equal(
        pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)
    ):
        raise ValueError("Content features are not aligned to item_idx.")
    has_content = features.has_any_content.astype(bool).to_numpy()
    if not np.array_equal(has_content, np.linalg.norm(content, axis=1) > 1e-12):
        raise ValueError("Content flags disagree with embedding rows.")
    if not has_content[candidates].all():
        raise ValueError("Validation candidate without content.")

    profiles, profile_valid, history_counts = build_profiles(
        train, content, has_content
    )
    history_features = np.log1p(history_counts.astype(np.float32))
    history_features /= max(float(history_features.max()), 1.0)

    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    adjacency = make_adjacency(GRAPH_FILE, device)
    truth, eval_users = make_truth(val)
    positive_map = make_positive_map(train)

    # CRITICAL: initialize exactly one model, calibrate it, then train it.
    model = CalibratedPersonalizedFusionLightGCN(
        content,
        has_content.astype(np.float32),
        warm_mask,
        profiles,
        history_features,
        profile_valid.astype(np.float32),
    ).to(device)

    calibration_rng = np.random.default_rng(NEGATIVE_SEED)
    calibration_pairs = sample_pairs(
        train, warm_items, positive_map, calibration_rng, CALIBRATION_PAIRS
    )

    section("CALIBRATING THE SAME MODEL INSTANCE")
    calibration = estimate_calibration(
        model, adjacency, calibration_pairs, device
    )
    model.set_calibration(calibration)
    print(json.dumps(calibration, indent=4))

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
    )

    config = {
        "model": "Personalized Fusion LightGCN V2.4 Exact Control",
        "protocol": "Strict Item Cold-Start",
        "controlled_change_vs_v2": "calibration estimated from the same model instance; exact V2 sampling and optimizer schedule",
        "calibration": calibration,
        "calibration_policy": "fixed after initialization; no per-epoch refresh",
        "gate_inputs": [
            "LightGCN user embedding",
            "projected warm-history semantic profile",
            "normalized log1p warm-history count",
            "profile validity",
        ],
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "bpr_regularization": BPR_REG,
        "batch_size": BATCH_SIZE,
        "samples_per_epoch": SAMPLES_PER_EPOCH,
        "micro_batches_per_epoch": 4,
        "optimizer_updates_per_epoch": 4,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "seed": SEED,
        "train_interactions": int(len(train)),
        "validation_interactions": int(len(val)),
        "warm_items": int(len(warm_items)),
        "validation_candidates": int(len(candidates)),
    }
    atomic_json(config, OUT / "config.json")

    rng = np.random.default_rng(SEED + 2)
    history = []
    best_ndcg = -float("inf")
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    section("TRAINING PERSONALIZED FUSION V2.2")
    print(json.dumps(config, indent=4, ensure_ascii=False))

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        loss, n_samples = train_one_epoch(
            model, adjacency, optimizer, train, warm_items,
            positive_map, rng, device
        )

        val_metrics = evaluate(
            model, adjacency, candidates, truth, eval_users, device
        )
        scheduler.step(val_metrics["NDCG@20"])
        lr = float(optimizer.param_groups[0]["lr"])

        improved = val_metrics["NDCG@20"] > best_ndcg + MIN_DELTA
        if improved:
            best_ndcg = val_metrics["NDCG@20"]
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save({
                "epoch": epoch,
                "best_ndcg20": best_ndcg,
                "best_validation": val_metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            }, OUT / "best_model.pt")
        else:
            patience_counter += 1

        row = {
            "epoch": epoch,
            "train_loss": loss,
            "learning_rate": lr,
            "optimizer_updates": 1,
            "training_pairs": n_samples,
            "epoch_time_seconds": time.time() - epoch_start,
            **val_metrics,
            "patience_counter": patience_counter,
        }
        history.append(row)
        atomic_csv(pd.DataFrame(history), OUT / "training_history.csv")

        atomic_torch_save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "history": history,
        }, OUT / "last_checkpoint.pt")

        print("\n" + "-" * 72)
        print(f"Personalized Fusion V2.4 Exact Control | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {loss:.6f}")
        for key, value in val_metrics.items():
            if isinstance(value, (int, np.integer)):
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")
        print(f"Learning Rate: {lr:.7f}")
        print(f"Optimizer Updates: 1")
        print(f"Training Pairs: {n_samples:,}")
        print(f"Epoch Time: {time.time()-epoch_start:.2f}s")
        print(f"Patience: {patience_counter}/{PATIENCE}")

        if improved:
            print(f"New best Validation NDCG@20: {best_ndcg:.6f}")
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    best = torch.load(OUT / "best_model.pt", map_location="cpu", weights_only=False)
    summary = {
        "model": config["model"],
        "best_epoch": int(best_epoch),
        "best_validation_ndcg20": float(best_ndcg),
        "best_validation": best["best_validation"],
        "last_epoch": int(history[-1]["epoch"]),
        "last_gate_mean": float(history[-1]["gate_mean"]),
        "last_gate_std": float(history[-1]["gate_std"]),
        "total_training_time_seconds": float(time.time() - start_time),
        "early_stopping": bool(patience_counter >= PATIENCE),
        "config": config,
        "best_checkpoint": str(OUT / "best_model.pt"),
        "history": str(OUT / "training_history.csv"),
    }
    atomic_json(summary, OUT / "summary.json")
    atomic_json(summary["best_validation"], OUT / "validation_results.json")

    section("PERSONALIZED FUSION V2.2 COMPLETED")
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
