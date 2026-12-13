#!/usr/bin/env python3
"""
41_train_personalized_fusion_v2.py

Calibrated, history-aware Personalized Fusion LightGCN for Protocol C.

What changes relative to v1:
1. Branch score calibration:
   CF and semantic scores are centered/scaled using fixed statistics
   estimated from warm-training positive/negative pairs before training.
2. Richer user-conditioned gate:
   Gate receives the propagated CF user embedding, projected semantic
   user profile, log(1 + warm-history length), and profile-validity flag.
3. Multiple optimizer updates per epoch:
   Each update recomputes graph propagation after the previous update.
4. Validation remains strict:
   Rank only cold_validation_candidates.csv against
   cold_validation_interactions_content.csv.
5. No test interactions or test candidates are loaded.

Important:
- This is an exploratory model. Existing Cold Test results have already
  informed model development, so they are not an untouched confirmatory set.
- Gate variation is learned, not artificially forced by a variance penalty.
- Calibration statistics are fixed after initialization and saved in config.
- This script does not overwrite v1 outputs.

Outputs:
    experiments/results/personalized_fusion_v2/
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
# 1. Configuration
# ============================================================

SEED = 42
N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBED_DIM = 64
N_LAYERS = 3

BATCH_SIZE = 4096
UPDATES_PER_EPOCH = 4
MAX_EPOCHS = 40
PATIENCE = 10
MIN_DELTA = 1e-4

LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-6
BPR_REG = 1e-6
GRAD_CLIP = 5.0

GATE_HIDDEN = 64
CALIBRATION_PAIRS = 50000
NEGATIVE_SEED = SEED

TOP_K = [10, 20]
EVAL_BATCH_SIZE = 128

BASE = Path("data/splits/cold_start_rebalanced")
TRAIN_FILE = BASE / "warm_train.csv"
VAL_FILE = BASE / "cold_validation_interactions_content.csv"
WARM_ITEMS_FILE = BASE / "warm_items.csv"
COLD_VAL_ITEMS_FILE = BASE / "cold_validation_items.csv"
VAL_CANDIDATES_FILE = BASE / "cold_validation_candidates.csv"
GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_FILE = CONTENT_DIR / "game_embeddings.npy"
FEATURES_FILE = CONTENT_DIR / "content_features.csv"

OUT = Path("experiments/results/personalized_fusion_v2")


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
                            "game_idx", "game_index"] if c in df), None)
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


def build_user_profiles(train, content, has_content):
    users = train.user_idx.to_numpy(dtype=np.int64)
    items = train.item_idx.to_numpy(dtype=np.int64)
    mat = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (users, items)),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    if mat.nnz != len(train):
        raise ValueError("Warm interaction matrix nnz mismatch.")
    mat.data = has_content[mat.indices].astype(np.float32)
    mat.eliminate_zeros()
    sums = mat @ content
    counts = np.asarray(mat.sum(axis=1)).reshape(-1)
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
    idx = np.vstack([graph.row, graph.col]).astype(np.int64)
    return torch.sparse_coo_tensor(
        torch.from_numpy(idx),
        torch.from_numpy(graph.data),
        size=graph.shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()


def make_ground_truth(frame):
    truth = {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in frame.groupby("user_idx", sort=False)
    }
    return truth, np.asarray(sorted(truth), dtype=np.int64)


# ============================================================
# 3. Model
# ============================================================

class CalibratedPersonalizedFusionLightGCN(nn.Module):
    def __init__(
        self, content, has_content, warm_mask, user_profiles,
        history_features, profile_valid, calibration
    ):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBED_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBED_DIM)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        self.register_buffer("content", torch.as_tensor(content, dtype=torch.float32))
        self.register_buffer("content_mask", torch.as_tensor(has_content, dtype=torch.float32).view(-1, 1))
        self.register_buffer("warm_mask", torch.as_tensor(warm_mask, dtype=torch.float32).view(-1, 1))
        self.register_buffer("user_profiles", torch.as_tensor(user_profiles, dtype=torch.float32))
        self.register_buffer("history_features", torch.as_tensor(history_features, dtype=torch.float32).view(-1, 1))
        self.register_buffer("profile_valid", torch.as_tensor(profile_valid, dtype=torch.float32).view(-1, 1))

        self.content_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)
        self.profile_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)

        # User-specific gate receives collaborative, semantic, history and validity signals.
        self.gate_network = nn.Sequential(
            nn.Linear(EMBED_DIM * 2 + 2, GATE_HIDDEN),
            nn.ReLU(),
            nn.Linear(GATE_HIDDEN, 1),
        )
        nn.init.xavier_uniform_(self.gate_network[0].weight)
        nn.init.zeros_(self.gate_network[0].bias)
        nn.init.xavier_uniform_(self.gate_network[2].weight)
        nn.init.zeros_(self.gate_network[2].bias)

        self.register_buffer(
            "cf_center", torch.tensor(float(calibration["cf_center"]), dtype=torch.float32)
        )
        self.register_buffer(
            "cf_scale", torch.tensor(float(calibration["cf_scale"]), dtype=torch.float32)
        )
        self.register_buffer(
            "semantic_center", torch.tensor(float(calibration["semantic_center"]), dtype=torch.float32)
        )
        self.register_buffer(
            "semantic_scale", torch.tensor(float(calibration["semantic_scale"]), dtype=torch.float32)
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
        profile_proj = self.profile_projection(self.user_profiles)
        gate_input = torch.cat([
            user_emb,
            profile_proj,
            self.history_features,
            self.profile_valid,
        ], dim=1)
        return torch.sigmoid(self.gate_network(gate_input)).squeeze(-1)

    def calibrated_scores(self, user_ids, item_ids, user_emb, item_emb):
        gate_all = self.gates(user_emb)
        cf_raw = (user_emb[user_ids] * item_emb[item_ids]).sum(dim=1)
        sem_user = F.normalize(self.user_profiles[user_ids], dim=1, eps=1e-12)
        sem_item = F.normalize(self.content[item_ids], dim=1, eps=1e-12)
        sem_raw = (sem_user * sem_item).sum(dim=1)

        cf = (cf_raw - self.cf_center) / self.cf_scale
        sem = (sem_raw - self.semantic_center) / self.semantic_scale
        gate = gate_all[user_ids]
        fused = gate * cf + (1.0 - gate) * sem
        return fused, cf, sem, gate

    def candidate_scores(self, user_ids, candidate_ids, user_emb, item_emb):
        gate_all = self.gates(user_emb)
        candidates = torch.as_tensor(candidate_ids, dtype=torch.long, device=user_emb.device)

        cf_raw = user_emb[user_ids] @ item_emb[candidates].T
        sem_user = F.normalize(self.user_profiles[user_ids], dim=1, eps=1e-12)
        sem_item = F.normalize(self.content[candidates], dim=1, eps=1e-12)
        sem_raw = sem_user @ sem_item.T

        cf = (cf_raw - self.cf_center) / self.cf_scale
        sem = (sem_raw - self.semantic_center) / self.semantic_scale
        gate = gate_all[user_ids].unsqueeze(1)
        return gate * cf + (1.0 - gate) * sem, gate_all


# ============================================================
# 4. Warm pair sampling and fixed calibration
# ============================================================

def make_user_positive_map(train):
    return {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in train.groupby("user_idx", sort=False)
    }


def sample_pairs(train, warm_items, user_positive, rng, n):
    users = train.user_idx.to_numpy(dtype=np.int64)
    positives = train.item_idx.to_numpy(dtype=np.int64)
    selected = rng.integers(0, len(train), size=n)
    u = users[selected]
    p = positives[selected]
    neg = np.empty(n, dtype=np.int64)

    for j, user in enumerate(u):
        positives_u = user_positive[int(user)]
        for _ in range(100):
            candidate = int(warm_items[rng.integers(0, len(warm_items))])
            if candidate not in positives_u:
                neg[j] = candidate
                break
        else:
            allowed = np.setdiff1d(
                warm_items, np.fromiter(positives_u, dtype=np.int64)
            )
            if len(allowed) == 0:
                raise RuntimeError(f"No warm negative for user {user}")
            neg[j] = int(rng.choice(allowed))
    return u, p, neg


@torch.no_grad()
def estimate_calibration(model, adjacency, train, warm_items,
                         user_positive, device, seed):
    """
    Estimate fixed centers/scales from pooled warm positive and negative
    branch scores at initialization. Use pooled score standard deviations
    (not pairwise margins) so the same affine transform applies at validation.
    """
    model.eval()
    user_emb, item_emb = model.propagate(adjacency)
    rng = np.random.default_rng(seed)
    u_np, p_np, n_np = sample_pairs(
        train, warm_items, user_positive, rng, CALIBRATION_PAIRS
    )

    cf_values, sem_values = [], []
    for start in range(0, CALIBRATION_PAIRS, BATCH_SIZE):
        end = min(start + BATCH_SIZE, CALIBRATION_PAIRS)
        u = torch.as_tensor(u_np[start:end], dtype=torch.long, device=device)
        p = torch.as_tensor(p_np[start:end], dtype=torch.long, device=device)
        n = torch.as_tensor(n_np[start:end], dtype=torch.long, device=device)

        cf_p = (user_emb[u] * item_emb[p]).sum(dim=1)
        cf_n = (user_emb[u] * item_emb[n]).sum(dim=1)
        profile = F.normalize(model.user_profiles[u], dim=1, eps=1e-12)
        sem_p = (profile * F.normalize(model.content[p], dim=1, eps=1e-12)).sum(dim=1)
        sem_n = (profile * F.normalize(model.content[n], dim=1, eps=1e-12)).sum(dim=1)

        cf_values.extend([cf_p.cpu().numpy(), cf_n.cpu().numpy()])
        sem_values.extend([sem_p.cpu().numpy(), sem_n.cpu().numpy()])

    cf = np.concatenate(cf_values)
    sem = np.concatenate(sem_values)
    calibration = {
        "cf_center": float(cf.mean()),
        "cf_scale": float(max(cf.std(), 1e-6)),
        "semantic_center": float(sem.mean()),
        "semantic_scale": float(max(sem.std(), 1e-6)),
        "method": "fixed pooled mean/std from initialized warm BPR positive and negative scores",
        "sampled_pairs": int(CALIBRATION_PAIRS),
    }
    return calibration


# ============================================================
# 5. Validation
# ============================================================

@torch.no_grad()
def evaluate(model, adjacency, candidates, ground_truth, eval_users, device):
    model.eval()
    user_emb, item_emb = model.propagate(adjacency)
    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    gate_all = model.gates(user_emb)
    candidate_set = set(candidates.tolist())

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(batch, dtype=torch.long, device=device)
        scores, _ = model.candidate_scores(users_t, candidates, user_emb, item_emb)
        scores_np = scores.cpu().numpy()

        for row, user in enumerate(batch):
            truth = ground_truth[int(user)]
            if not truth.issubset(candidate_set):
                raise ValueError(f"Validation target outside candidates: user {user}")
            order = np.lexsort((candidates, -scores_np[row]))
            ranked = candidates[order]
            for k in TOP_K:
                hits = [1 if int(x) in truth else 0 for x in ranked[:k]]
                recall = sum(hits) / len(truth)
                dcg = sum(h / np.log2(r + 2) for r, h in enumerate(hits))
                ideal = min(len(truth), k)
                idcg = sum(1 / np.log2(r + 2) for r in range(ideal))
                recalls[k].append(recall)
                ndcgs[k].append(dcg / idcg if idcg else 0.0)

    gate_eval = gate_all[eval_users]
    result = {
        "users_evaluated": int(len(eval_users)),
        "validation_interactions": int(sum(len(ground_truth[int(u)]) for u in eval_users)),
        "cold_validation_candidates": int(len(candidates)),
        "gate_mean": float(gate_eval.mean().cpu()),
        "gate_std": float(gate_eval.std(unbiased=False).cpu()),
        "gate_p10": float(torch.quantile(gate_eval, .10).cpu()),
        "gate_p50": float(torch.quantile(gate_eval, .50).cpu()),
        "gate_p90": float(torch.quantile(gate_eval, .90).cpu()),
    }
    for k in TOP_K:
        result[f"Recall@{k}"] = float(np.mean(recalls[k]))
        result[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))
    return result


# ============================================================
# 6. Training
# ============================================================

def train_epoch(model, adjacency, optimizer, train, warm_items,
                user_positive, rng, device):
    model.train()
    total_loss = 0.0
    total_pairs = 0

    for _ in range(UPDATES_PER_EPOCH):
        # Recompute graph propagation after every optimizer update.
        user_emb, item_emb = model.propagate(adjacency)
        u_np, p_np, n_np = sample_pairs(
            train, warm_items, user_positive, rng, BATCH_SIZE
        )
        u = torch.as_tensor(u_np, dtype=torch.long, device=device)
        p = torch.as_tensor(p_np, dtype=torch.long, device=device)
        n = torch.as_tensor(n_np, dtype=torch.long, device=device)

        fused_p, cf_p, sem_p, gate_p = model.calibrated_scores(
            u, p, user_emb, item_emb
        )
        fused_n, cf_n, sem_n, gate_n = model.calibrated_scores(
            u, n, user_emb, item_emb
        )

        pair_loss = -F.logsigmoid(fused_p - fused_n).mean()
        reg = (
            user_emb[u].pow(2).sum(dim=1).mean()
            + item_emb[p].pow(2).sum(dim=1).mean()
            + item_emb[n].pow(2).sum(dim=1).mean()
        )
        loss = pair_loss + BPR_REG * reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        total_loss += float(loss.detach().cpu()) * len(u)
        total_pairs += len(u)

    return total_loss / max(total_pairs, 1), total_pairs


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
        raise ValueError("Warm and cold-validation item partitions overlap.")
    if not np.isin(candidates, cold_val_items).all():
        raise ValueError("Validation candidates outside cold-validation partition.")
    if not np.isin(val.item_idx.unique(), candidates).all():
        raise ValueError("Validation targets outside candidate catalog.")

    content = np.array(np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True)
    features = pd.read_csv(FEATURES_FILE, low_memory=False)
    if content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content shape: {content.shape}")
    if not np.array_equal(pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)):
        raise ValueError("Content rows are not item_idx aligned.")
    has_content = features.has_any_content.astype(bool).to_numpy()
    if not has_content[candidates].all():
        raise ValueError("Validation candidates contain items without content.")

    profiles, profile_valid, history_counts = build_user_profiles(
        train, content, has_content
    )
    history_features = np.log1p(history_counts.astype(np.float32))
    history_features /= max(float(history_features.max()), 1.0)

    ground_truth, eval_users = make_ground_truth(val)
    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    adjacency = make_adjacency(GRAPH_FILE, device)
    user_positive = make_user_positive_map(train)
    rng = np.random.default_rng(NEGATIVE_SEED)

    # Build a model once to estimate calibration, then instantiate final model
    # with fixed calibration buffers.
    provisional = CalibratedPersonalizedFusionLightGCN(
        content, has_content.astype(np.float32), warm_mask,
        profiles, history_features, profile_valid,
        {"cf_center": 0.0, "cf_scale": 1.0,
         "semantic_center": 0.0, "semantic_scale": 1.0}
    ).to(device)

    section("ESTIMATING FIXED BRANCH CALIBRATION")
    calibration = estimate_calibration(
        provisional, adjacency, train, warm_items,
        user_positive, device, SEED + 1
    )
    print(json.dumps(calibration, indent=4))

    model = CalibratedPersonalizedFusionLightGCN(
        content, has_content.astype(np.float32), warm_mask,
        profiles, history_features, profile_valid, calibration
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
    )

    config = {
        "model": "Calibrated History-Aware Personalized Fusion LightGCN v2",
        "protocol": "Strict Item Cold-Start",
        "score": "gate_u * standardized_CF_score + (1-gate_u) * standardized_semantic_score",
        "gate_inputs": [
            "LightGCN user embedding",
            "projected warm-history semantic profile",
            "normalized log1p warm-history interaction count",
            "content-profile-validity indicator",
        ],
        "calibration": calibration,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "bpr_regularization": BPR_REG,
        "batch_size": BATCH_SIZE,
        "optimizer_updates_per_epoch": UPDATES_PER_EPOCH,
        "pairs_per_epoch": BATCH_SIZE * UPDATES_PER_EPOCH,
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

    history = []
    best_ndcg = -float("inf")
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    section("TRAINING PERSONALIZED FUSION V2")
    print(json.dumps(config, indent=4, ensure_ascii=False))

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        loss, n_pairs = train_epoch(
            model, adjacency, optimizer, train, warm_items,
            user_positive, rng, device
        )
        val_metrics = evaluate(
            model, adjacency, candidates, ground_truth, eval_users, device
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
            "optimizer_updates": UPDATES_PER_EPOCH,
            "training_pairs": n_pairs,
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
        print(f"Personalized Fusion v2 | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {loss:.6f}")
        for key, value in val_metrics.items():
            if isinstance(value, (int, np.integer)):
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")
        print(f"Learning Rate: {lr:.7f}")
        print(f"Optimizer Updates: {UPDATES_PER_EPOCH}")
        print(f"Training Pairs: {n_pairs:,}")
        print(f"Epoch Time: {time.time()-epoch_start:.2f}s")
        print(f"Patience: {patience_counter}/{PATIENCE}")

        if improved:
            print(f"New best Validation NDCG@20: {best_ndcg:.6f}")
        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    best_ckpt = torch.load(
        OUT / "best_model.pt", map_location="cpu", weights_only=False
    )
    summary = {
        "model": config["model"],
        "best_epoch": int(best_epoch),
        "best_validation_ndcg20": float(best_ndcg),
        "best_validation": best_ckpt["best_validation"],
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

    section("PERSONALIZED FUSION V2 COMPLETED")
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
