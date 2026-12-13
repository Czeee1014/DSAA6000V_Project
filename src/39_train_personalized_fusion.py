#!/usr/bin/env python3
"""
39_train_personalized_fusion.py

Exploratory user-conditioned fusion model for Protocol C strict item cold-start.

Research motivation:
The previous global-gate Content-Enhanced LightGCN underperformed a
warm-history Content-Based profile and showed severe recommendation exposure
concentration. This experiment replaces a single global fusion coefficient
with a user-conditioned gate.

For user u:
    p_u = normalized mean of content embeddings from warm_train history
    g_u = sigmoid(MLP([LightGCN_user_u, projected(p_u)]))

For candidate item i:
    z_i = W_c c_i

    collaborative_content_score(u,i) = LightGCN_user_u dot z_i
    semantic_score(u,i) = cosine(p_u, c_i)

    score(u,i) = g_u * collaborative_content_score
                 + (1 - g_u) * semantic_score

Training:
- Only warm_train interactions are used.
- BPR positive and negative items are warm items only.
- The personalized gate and content projection are learned using warm-item
  BPR supervision.
- Validation ranks only cold_validation_candidates.csv.
- Test interactions are never loaded by this script.

IMPORTANT:
This is an exploratory model, not a guaranteed improvement. Because the
existing Cold Test set has already been inspected in previous analyses, any
model iteration informed by those results is exploratory. Do not present that
same test set as an untouched confirmatory test after tuning.

Outputs:
    experiments/results/personalized_fusion/
        best_model.pt
        last_checkpoint.pt
        training_history.csv
        validation_results.json
        summary.json
"""

import json
import math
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
SAMPLES_PER_EPOCH = 409600
MAX_EPOCHS = 60
PATIENCE = 12
MIN_DELTA = 1e-4

LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-5
BPR_REG = 1e-5
GATE_HIDDEN = 64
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

OUT = Path("experiments/results/personalized_fusion")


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
    df = pd.read_csv(path, low_memory=False)
    col = next((c for c in ["item_idx", "item_index", "item_id_idx",
                            "game_idx", "game_index"] if c in df), None)
    if col is None:
        raise ValueError(f"No item index column in {path}")
    x = pd.to_numeric(df[col], errors="coerce")
    if x.isna().any():
        raise ValueError(f"Invalid IDs in {path}")
    ids = x.astype(np.int64).to_numpy()
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {path}")
    return np.sort(ids)


def read_interactions(path, name):
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int64, "item_idx": np.int64},
    )
    if df.empty or df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Empty or duplicate interactions: {name}")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"User index out of range in {name}")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"Item index out of range in {name}")
    return df


def normalize_rows(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    out = np.zeros_like(x, dtype=np.float32)
    valid = norm[:, 0] > 1e-12
    out[valid] = x[valid] / norm[valid]
    return out, valid


def build_user_profiles(train, content, has_content):
    u = train.user_idx.to_numpy(dtype=np.int64)
    i = train.item_idx.to_numpy(dtype=np.int64)
    mat = sp.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (u, i)),
        shape=(N_USERS, N_ITEMS),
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
    return profiles, valid & nonzero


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


# ============================================================
# 3. Personalized fusion model
# ============================================================

class PersonalizedFusionLightGCN(nn.Module):
    def __init__(self, content, has_content, warm_mask, user_profiles):
        super().__init__()
        self.user_embedding = nn.Embedding(N_USERS, EMBED_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBED_DIM)
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        self.register_buffer("content", torch.as_tensor(content, dtype=torch.float32))
        self.register_buffer("content_mask", torch.as_tensor(has_content, dtype=torch.float32).view(-1, 1))
        self.register_buffer("warm_mask", torch.as_tensor(warm_mask, dtype=torch.float32).view(-1, 1))
        self.register_buffer("user_profiles", torch.as_tensor(user_profiles, dtype=torch.float32))
        self.register_buffer("profile_valid", torch.as_tensor(
            np.linalg.norm(user_profiles, axis=1) > 1e-12, dtype=torch.bool
        ))

        self.content_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)
        self.profile_projection = nn.Linear(CONTENT_DIM, EMBED_DIM, bias=False)
        self.gate_network = nn.Sequential(
            nn.Linear(EMBED_DIM * 2, GATE_HIDDEN),
            nn.ReLU(),
            nn.Linear(GATE_HIDDEN, 1),
        )
        nn.init.constant_(self.gate_network[-1].bias, 0.0)
        self.n_layers = N_LAYERS

    def propagate(self, adjacency):
        projected_content = self.content_projection(self.content) * self.content_mask
        initial_items = (
            self.item_embedding.weight * self.warm_mask
            + projected_content
        )
        all_emb = torch.cat([self.user_embedding.weight, initial_items], dim=0)
        layers = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            layers.append(all_emb)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return final[:N_USERS], final[N_USERS:], projected_content

    def personalized_gate(self, user_emb):
        profile = self.profile_projection(self.user_profiles)
        gate_input = torch.cat([user_emb, profile], dim=1)
        return torch.sigmoid(self.gate_network(gate_input)).squeeze(-1)

    def score_pairs(self, user_ids, item_ids, user_emb, item_emb, projected_content):
        gate = self.personalized_gate(user_emb)
        cf_score = (user_emb[user_ids] * item_emb[item_ids]).sum(dim=1)
        semantic_user = F.normalize(
            self.user_profiles[user_ids], p=2, dim=1, eps=1e-12
        )
        semantic_item = F.normalize(
            self.content[item_ids], p=2, dim=1, eps=1e-12
        )
        semantic_score = (semantic_user * semantic_item).sum(dim=1)
        return gate[user_ids] * cf_score + (1.0 - gate[user_ids]) * semantic_score

    def score_candidates(self, user_ids, candidate_ids, user_emb, item_emb):
        gate_all = self.personalized_gate(user_emb)
        candidate_tensor = torch.as_tensor(
            candidate_ids, dtype=torch.long, device=user_emb.device
        )
        semantic_users = F.normalize(
            self.user_profiles[user_ids], p=2, dim=1, eps=1e-12
        )
        semantic_items = F.normalize(
            self.content[candidate_tensor], p=2, dim=1, eps=1e-12
        )
        cf = user_emb[user_ids] @ item_emb[candidate_tensor].T
        semantic = semantic_users @ semantic_items.T
        gates = gate_all[user_ids].unsqueeze(1)
        return gates * cf + (1.0 - gates) * semantic, gate_all


# ============================================================
# 4. Validation
# ============================================================

@torch.no_grad()
def evaluate(model, adjacency, candidates, ground_truth, eval_users, device):
    model.eval()
    user_emb, item_emb, _ = model.propagate(adjacency)
    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    candidate_tensor = torch.as_tensor(candidates, dtype=torch.long, device=device)
    candidate_set = set(candidates.tolist())

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(batch, dtype=torch.long, device=device)
        scores, _ = model.score_candidates(users_t, candidates, user_emb, item_emb)
        scores_np = scores.cpu().numpy()

        for row, user in enumerate(batch):
            truth = ground_truth[int(user)]
            if not truth.issubset(candidate_set):
                raise ValueError(f"Validation target outside candidates for user {user}")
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

    metrics = {
        "users_evaluated": int(len(eval_users)),
        "validation_interactions": int(sum(len(ground_truth[int(u)]) for u in eval_users)),
        "cold_validation_candidates": int(len(candidates)),
    }
    for k in TOP_K:
        metrics[f"Recall@{k}"] = float(np.mean(recalls[k]))
        metrics[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    user_gate = model.personalized_gate(user_emb)
    metrics["gate_mean"] = float(user_gate[eval_users].mean().cpu().item())
    metrics["gate_std"] = float(user_gate[eval_users].std(unbiased=False).cpu().item())
    metrics["gate_p10"] = float(torch.quantile(user_gate[eval_users], 0.10).cpu().item())
    metrics["gate_p90"] = float(torch.quantile(user_gate[eval_users], 0.90).cpu().item())
    return metrics


# ============================================================
# 5. Training data and negative sampling
# ============================================================

def make_user_positive_map(train):
    return {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in train.groupby("user_idx", sort=False)
    }


def sample_bpr_pairs(train, warm_items, user_positive, rng, n_samples):
    users = train.user_idx.to_numpy(dtype=np.int64)
    positives = train.item_idx.to_numpy(dtype=np.int64)
    pick = rng.integers(0, len(train), size=n_samples)
    u = users[pick]
    pos = positives[pick]
    neg = np.empty(n_samples, dtype=np.int64)
    warm = warm_items

    for idx, user in enumerate(u):
        positives_u = user_positive[int(user)]
        for _ in range(100):
            candidate = int(warm[rng.integers(0, len(warm))])
            if candidate not in positives_u:
                neg[idx] = candidate
                break
        else:
            allowed = np.setdiff1d(warm, np.fromiter(positives_u, dtype=np.int64))
            if len(allowed) == 0:
                raise RuntimeError(f"No negative warm item for user {user}")
            neg[idx] = int(rng.choice(allowed))
    return u, pos, neg


def train_one_epoch(model, adjacency, optimizer, train, warm_items,
                    user_positive, rng, device, epoch):
    model.train()
    user_emb, item_emb, projected_content = model.propagate(adjacency)

    n_samples = min(SAMPLES_PER_EPOCH, max(len(train), BATCH_SIZE))
    u_np, p_np, n_np = sample_bpr_pairs(
        train, warm_items, user_positive, rng, n_samples
    )

    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    # One optimizer update per sampled epoch batch. Graph propagation is
    # computed once, so this keeps the T4 workload manageable.
    for start in range(0, n_samples, BATCH_SIZE):
        u = torch.as_tensor(u_np[start:start+BATCH_SIZE], dtype=torch.long, device=device)
        p = torch.as_tensor(p_np[start:start+BATCH_SIZE], dtype=torch.long, device=device)
        n = torch.as_tensor(n_np[start:start+BATCH_SIZE], dtype=torch.long, device=device)

        gates = model.personalized_gate(user_emb)
        cf_pos = (user_emb[u] * item_emb[p]).sum(dim=1)
        cf_neg = (user_emb[u] * item_emb[n]).sum(dim=1)

        profile = F.normalize(model.user_profiles[u], p=2, dim=1, eps=1e-12)
        pos_content = F.normalize(model.content[p], p=2, dim=1, eps=1e-12)
        neg_content = F.normalize(model.content[n], p=2, dim=1, eps=1e-12)
        sem_pos = (profile * pos_content).sum(dim=1)
        sem_neg = (profile * neg_content).sum(dim=1)

        gate = gates[u]
        pos_score = gate * cf_pos + (1.0 - gate) * sem_pos
        neg_score = gate * cf_neg + (1.0 - gate) * sem_neg
        pair_loss = -F.logsigmoid(pos_score - neg_score).mean()

        reg = (
            user_emb[u].pow(2).sum(dim=1).mean()
            + item_emb[p].pow(2).sum(dim=1).mean()
            + item_emb[n].pow(2).sum(dim=1).mean()
        )
        loss = pair_loss + BPR_REG * reg
        (loss * (len(u) / n_samples)).backward(retain_graph=True)
        total_loss += float(loss.detach().cpu().item()) * len(u) / n_samples

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return total_loss, n_samples


# ============================================================
# 6. Main
# ============================================================

def main():
    seed_everything(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

    section("LOADING STRICT COLD-START TRAIN / VALIDATION DATA")
    train = read_interactions(TRAIN_FILE, "warm_train")
    val = read_interactions(VAL_FILE, "cold validation")
    warm_items = read_ids(WARM_ITEMS_FILE)
    cold_val_items = read_ids(COLD_VAL_ITEMS_FILE)
    candidates = read_ids(VAL_CANDIDATES_FILE)

    if not np.isin(train.item_idx.unique(), warm_items).all():
        raise ValueError("Training interactions contain non-warm items.")
    if np.intersect1d(warm_items, cold_val_items).size:
        raise ValueError("Warm and cold-validation item sets overlap.")
    if not np.isin(candidates, cold_val_items).all():
        raise ValueError("Validation candidates outside cold-validation partition.")
    if not np.isin(val.item_idx.unique(), candidates).all():
        raise ValueError("Validation targets outside candidate set.")

    content = np.array(np.load(CONTENT_FILE, mmap_mode="r"), dtype=np.float32, copy=True)
    features = pd.read_csv(FEATURES_FILE, low_memory=False)
    if content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content shape: {content.shape}")
    if not np.array_equal(pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)):
        raise ValueError("Content embedding rows are not item_idx aligned.")
    has_content = features.has_any_content.astype(bool).to_numpy()
    if not has_content[candidates].all():
        raise ValueError("Validation candidates include items without content.")

    profiles, profile_valid = build_user_profiles(train, content, has_content)
    print("Warm interactions:", f"{len(train):,}")
    print("Validation interactions:", f"{len(val):,}")
    print("Warm items:", len(warm_items))
    print("Validation candidates:", len(candidates))
    print("Users with valid warm semantic profiles:", int(profile_valid.sum()))

    ground_truth = {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in val.groupby("user_idx", sort=False)
    }
    eval_users = np.asarray(sorted(ground_truth), dtype=np.int64)

    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0
    model = PersonalizedFusionLightGCN(
        content, has_content.astype(np.float32), warm_mask, profiles
    ).to(device)
    adjacency = make_adjacency(GRAPH_FILE, device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4, min_lr=1e-5
    )
    user_positive = make_user_positive_map(train)
    rng = np.random.default_rng(NEGATIVE_SEED)

    config = {
        "model": "Personalized Fusion LightGCN",
        "protocol": "Strict Item Cold-Start",
        "fusion": "user-conditioned gate over collaborative and semantic scores",
        "score": "gate_u * CF_dot + (1-gate_u) * semantic_cosine",
        "profile_source": str(TRAIN_FILE),
        "negative_sampling": "unobserved warm items only",
        "embedding_dim": EMBED_DIM,
        "content_dim": CONTENT_DIM,
        "gcn_layers": N_LAYERS,
        "gate_hidden": GATE_HIDDEN,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "bpr_regularization": BPR_REG,
        "batch_size": BATCH_SIZE,
        "optimizer_updates_per_epoch": 1,
        "sampled_bpr_pairs_per_epoch": SAMPLES_PER_EPOCH,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "seed": SEED,
        "train_interactions": int(len(train)),
        "validation_interactions": int(len(val)),
        "validation_candidates": int(len(candidates)),
    }
    atomic_json(config, OUT / "config.json")

    history = []
    best_ndcg = -float("inf")
    best_epoch = 0
    patience_counter = 0
    start_time = time.time()

    section("PERSONALIZED FUSION TRAINING")
    print(json.dumps(config, indent=4))

    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.time()
        loss, n_samples = train_one_epoch(
            model, adjacency, optimizer, train, warm_items,
            user_positive, rng, device, epoch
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
            checkpoint = {
                "epoch": epoch,
                "best_ndcg20": best_ndcg,
                "best_validation": val_metrics,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
            }
            atomic_torch_save(checkpoint, OUT / "best_model.pt")
        else:
            patience_counter += 1

        row = {
            "epoch": epoch,
            "train_loss": loss,
            "learning_rate": lr,
            "gate_mean_validation": val_metrics["gate_mean"],
            "gate_std_validation": val_metrics["gate_std"],
            "gate_p10": val_metrics["gate_p10"],
            "gate_p90": val_metrics["gate_p90"],
            **{k: v for k, v in val_metrics.items() if k.startswith("Recall") or k.startswith("NDCG")},
            "patience_counter": patience_counter,
            "epoch_time_seconds": time.time() - epoch_start,
            "training_samples": n_samples,
        }
        history.append(row)
        atomic_csv(pd.DataFrame(history), OUT / "training_history.csv")

        last = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "history": history,
        }
        atomic_torch_save(last, OUT / "last_checkpoint.pt")

        print("\n" + "-" * 72)
        print(f"Personalized Fusion | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {loss:.6f}")
        for key, value in val_metrics.items():
            if isinstance(value, (int, np.integer)):
                print(f"{key}: {value:,}")
            elif isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
        print(f"Learning Rate: {lr:.7f}")
        print("Optimizer Updates: 1")
        print(f"Training Samples: {n_samples:,}")
        print(f"Epoch Time: {time.time()-epoch_start:.2f}s")
        if improved:
            print(f"New best validation NDCG@20: {best_ndcg:.6f}")
        else:
            print(f"No significant improvement: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    summary = {
        "model": "Personalized Fusion LightGCN",
        "best_epoch": int(best_epoch),
        "best_validation_ndcg20": float(best_ndcg),
        "last_epoch": int(history[-1]["epoch"]),
        "best_validation": (
            torch.load(OUT / "best_model.pt", map_location="cpu", weights_only=False)["best_validation"]
            if (OUT / "best_model.pt").exists() else None
        ),
        "final_gate_mean": float(history[-1]["gate_mean_validation"]),
        "total_training_time_seconds": float(time.time() - start_time),
        "early_stopping": bool(patience_counter >= PATIENCE),
        "config": config,
        "history_file": str(OUT / "training_history.csv"),
        "best_checkpoint": str(OUT / "best_model.pt"),
    }
    atomic_json(summary, OUT / "summary.json")
    atomic_json(summary.get("best_validation") or {}, OUT / "validation_results.json")

    section("PERSONALIZED FUSION TRAINING COMPLETED")
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
