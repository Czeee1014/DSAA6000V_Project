import json
import random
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

EMBEDDING_DIM = 64
N_LAYERS = 3

BATCH_SIZE = 4096
ACCUMULATION_STEPS = 4
EVAL_BATCH_SIZE = 128

LEARNING_RATE = 0.001
REG_WEIGHT = 1e-3

MAX_EPOCHS = 300

# More conservative stopping for LightGCN's delayed improvement.
PATIENCE = 40
MIN_DELTA = 1e-4

# Allow more time before reducing the learning rate.
SCHEDULER_PATIENCE = 10
SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-5

TOP_K = [10, 20]

SPLITS = ["S80", "S60", "S40", "S20", "S10"]

SPLIT_ROOT = Path("data/splits/sparsity")
GRAPH_ROOT = Path("data/graphs/sparsity")

# New output directory: do not overwrite the first, prematurely-stopped run.
OUTPUT_ROOT = Path("experiments/results/lightgcn_sparsity_v2")


# ============================================================
# 2. Reproducibility, device and atomic file operations
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("CUDA available:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("CUDA unavailable. Using CPU.")
    return device


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def gpu_memory():
    if not torch.cuda.is_available():
        return None
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / 1024**3, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / 1024**3, 3),
    }


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def atomic_json_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


# ============================================================
# 3. Data loading and integrity checks
# ============================================================

def load_interactions(path, name):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")

    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32},
    )

    if df.empty:
        raise ValueError(f"{name} data is empty: {path}")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate user-item pairs in {name}: {path}")

    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"User index out of range in {name}")

    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"Item index out of range in {name}")

    return df


def assert_no_pair_overlap(train, validation, test):
    train_keys = np.sort(
        train.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + train.item_idx.to_numpy(dtype=np.int64)
    )
    val_keys = (
        validation.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + validation.item_idx.to_numpy(dtype=np.int64)
    )
    test_keys = (
        test.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + test.item_idx.to_numpy(dtype=np.int64)
    )

    def overlaps(sorted_reference, candidates):
        pos = np.searchsorted(sorted_reference, candidates)
        valid = pos < len(sorted_reference)
        found = np.zeros(len(candidates), dtype=bool)
        found[valid] = sorted_reference[pos[valid]] == candidates[valid]
        return bool(found.any())

    if overlaps(train_keys, val_keys):
        raise ValueError("Training-validation pair overlap detected")
    if overlaps(train_keys, test_keys):
        raise ValueError("Training-test pair overlap detected")
    if overlaps(np.sort(val_keys), test_keys):
        raise ValueError("Validation-test pair overlap detected")


def build_train_matrix(train):
    matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (train.user_idx.to_numpy(), train.item_idx.to_numpy()),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    matrix.eliminate_zeros()
    if matrix.nnz != len(train):
        raise ValueError("Training matrix nnz does not match unique interactions")
    return matrix


def prepare_ground_truth(df):
    truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in df.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(truth), dtype=np.int64)
    return truth, users


# ============================================================
# 4. Graph loading and LightGCN
# ============================================================

def load_graph(split, device):
    graph_path = GRAPH_ROOT / split / "normalized_adjacency.npz"
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph not found: {graph_path}")

    scipy_adj = sp.load_npz(graph_path).tocoo().astype(np.float32)
    expected_shape = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)

    if scipy_adj.shape != expected_shape:
        raise ValueError(
            f"{split} graph shape {scipy_adj.shape}; expected {expected_shape}"
        )

    if (scipy_adj - scipy_adj.T).nnz != 0:
        raise ValueError(f"{split} normalized adjacency is not symmetric")

    indices = np.vstack([scipy_adj.row, scipy_adj.col]).astype(np.int64)
    values = scipy_adj.data.astype(np.float32, copy=False)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected_shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    print(
        f"{split} graph: shape={tuple(adjacency.shape)}, "
        f"nnz={adjacency._nnz():,}"
    )
    return adjacency


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, n_layers):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def compute_embeddings(self, adjacency):
        all_emb = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight],
            dim=0,
        )
        layer_embeddings = [all_emb]

        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            layer_embeddings.append(all_emb)

        final_emb = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        return final_emb[:self.n_users], final_emb[self.n_users:]

    def score_batch(self, users, pos_items, neg_items, user_emb, item_emb):
        u = user_emb[users]
        p = item_emb[pos_items]
        n = item_emb[neg_items]

        pos_scores = (u * p).sum(dim=1)
        neg_scores = (u * n).sum(dim=1)

        ego_u = self.user_embedding(users)
        ego_p = self.item_embedding(pos_items)
        ego_n = self.item_embedding(neg_items)

        return pos_scores, neg_scores, ego_u, ego_p, ego_n


# ============================================================
# 5. Negative sampling and BPR loss
# ============================================================

def sample_negative_items(users, positive_keys, rng):
    users = np.asarray(users, dtype=np.int64)

    negatives = rng.integers(
        0, N_ITEMS, size=len(users), dtype=np.int64
    )

    def invalid_mask(candidates):
        keys = users * N_ITEMS + candidates
        positions = np.searchsorted(positive_keys, keys)

        invalid = np.zeros(len(keys), dtype=bool)
        valid = np.flatnonzero(positions < len(positive_keys))
        invalid[valid] = positive_keys[positions[valid]] == keys[valid]
        return invalid

    invalid = invalid_mask(negatives)

    while invalid.any():
        negatives[invalid] = rng.integers(
            0, N_ITEMS, size=int(invalid.sum()), dtype=np.int64
        )
        invalid = invalid_mask(negatives)

    return negatives


def bpr_loss(pos_scores, neg_scores, ego_u, ego_p, ego_n):
    ranking = -F.logsigmoid(pos_scores - neg_scores).mean()
    reg = (
        ego_u.pow(2).sum(dim=1)
        + ego_p.pow(2).sum(dim=1)
        + ego_n.pow(2).sum(dim=1)
    ).mean()
    return ranking + REG_WEIGHT * reg


# ============================================================
# 6. Full-ranking evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, adjacency, ground_truth, eval_users, train_matrix, device):
    model.eval()
    user_emb, item_emb = model.compute_embeddings(adjacency)

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    max_k = max(TOP_K)

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )

        scores = (user_emb[users_t] @ item_emb.T).clone()

        # Mask only this split's observed training interactions.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen = train_matrix.indices[lo:hi]
            if len(seen):
                scores[row, seen] = -torch.inf

        top_items = torch.topk(
            scores, k=max_k, dim=1
        ).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            truth = ground_truth[int(user)]
            ranked = top_items[row].tolist()

            for k in TOP_K:
                hits = [
                    1 if item in truth else 0
                    for item in ranked[:k]
                ]

                recalls[k].append(sum(hits) / len(truth))

                dcg = sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                )

                ideal_len = min(len(truth), k)
                idcg = sum(
                    1 / np.log2(rank + 2)
                    for rank in range(ideal_len)
                )

                ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)

    results = {"users_evaluated": len(eval_users)}

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 7. Checkpoint and RNG state
# ============================================================

def capture_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_epoch,
    best_ndcg,
    best_validation,
    patience_reference,
    patience_counter,
    config,
    negative_rng,
    permutation_rng,
):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "patience_reference_ndcg20": patience_reference,
        "patience_counter": patience_counter,
        "config": config,
        "negative_rng_state": negative_rng.bit_generator.state,
        "permutation_rng_state": permutation_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            [x.cpu() for x in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_states(checkpoint, negative_rng, permutation_rng):
    if "negative_rng_state" in checkpoint:
        negative_rng.bit_generator.state = checkpoint["negative_rng_state"]

    if "permutation_rng_state" in checkpoint:
        permutation_rng.bit_generator.state = checkpoint["permutation_rng_state"]

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

    cuda_states = checkpoint.get("cuda_rng_state")
    if torch.cuda.is_available() and cuda_states is not None:
        torch.cuda.set_rng_state_all([
            state.detach().cpu().to(torch.uint8) for state in cuda_states
        ])


# ============================================================
# 8. One grouped training update
# ============================================================

def train_one_group(
    model,
    adjacency,
    optimizer,
    train_users,
    train_items,
    permutation,
    start_batch,
    end_batch,
    positive_keys,
    negative_rng,
    device,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    # One full graph propagation per group.
    forward_start = time.time()
    propagated_user_emb, propagated_item_emb = model.compute_embeddings(adjacency)
    synchronize(device)
    forward_time = time.time() - forward_start

    # Accumulate gradients on detached propagated embeddings.
    user_emb = propagated_user_emb.detach().requires_grad_(True)
    item_emb = propagated_item_emb.detach().requires_grad_(True)

    group_start = start_batch * BATCH_SIZE
    group_end = min(end_batch * BATCH_SIZE, len(permutation))
    group_size = group_end - group_start

    if group_size <= 0:
        raise ValueError("Empty training group")

    group_loss = 0.0
    batch_start_time = time.time()

    for batch_idx in range(start_batch, end_batch):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(permutation))
        indices = permutation[start:end]

        batch_users = train_users[indices]
        batch_pos = train_items[indices]
        batch_neg = sample_negative_items(
            batch_users, positive_keys, negative_rng
        )

        users_t = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )
        pos_t = torch.as_tensor(
            batch_pos, dtype=torch.long, device=device
        )
        neg_t = torch.as_tensor(
            batch_neg, dtype=torch.long, device=device
        )

        pos_scores, neg_scores, ego_u, ego_p, ego_n = model.score_batch(
            users_t, pos_t, neg_t, user_emb, item_emb
        )

        loss = bpr_loss(pos_scores, neg_scores, ego_u, ego_p, ego_n)
        batch_weight = len(indices) / group_size
        weighted_loss = loss * batch_weight

        weighted_loss.backward()
        group_loss += loss.item() * batch_weight

        del users_t, pos_t, neg_t
        del pos_scores, neg_scores, ego_u, ego_p, ego_n, loss, weighted_loss

    synchronize(device)
    batch_time = time.time() - batch_start_time

    # One backward through the graph propagation computation.
    backward_start = time.time()

    if user_emb.grad is None or item_emb.grad is None:
        raise RuntimeError("Embedding gradients were not accumulated")

    torch.autograd.backward(
        tensors=[propagated_user_emb, propagated_item_emb],
        grad_tensors=[user_emb.grad, item_emb.grad],
    )

    synchronize(device)
    backward_time = time.time() - backward_start

    optimizer.step()

    del propagated_user_emb, propagated_item_emb, user_emb, item_emb

    return {
        "loss": float(group_loss),
        "forward_time": forward_time,
        "batch_time": batch_time,
        "backward_time": backward_time,
        "samples": group_size,
    }


# ============================================================
# 9. One training epoch
# ============================================================

def train_one_epoch(
    model,
    adjacency,
    optimizer,
    train_users,
    train_items,
    positive_keys,
    negative_rng,
    permutation_rng,
    device,
):
    epoch_start = time.time()

    permutation = permutation_rng.permutation(len(train_users))
    num_batches = int(np.ceil(len(permutation) / BATCH_SIZE))
    num_groups = int(np.ceil(num_batches / ACCUMULATION_STEPS))

    total_loss = 0.0
    total_forward = 0.0
    total_batch = 0.0
    total_backward = 0.0
    total_samples = 0

    for group_idx in range(num_groups):
        start_batch = group_idx * ACCUMULATION_STEPS
        end_batch = min(start_batch + ACCUMULATION_STEPS, num_batches)

        stats = train_one_group(
            model=model,
            adjacency=adjacency,
            optimizer=optimizer,
            train_users=train_users,
            train_items=train_items,
            permutation=permutation,
            start_batch=start_batch,
            end_batch=end_batch,
            positive_keys=positive_keys,
            negative_rng=negative_rng,
            device=device,
        )

        total_loss += stats["loss"] * stats["samples"] / len(train_users)
        total_forward += stats["forward_time"]
        total_batch += stats["batch_time"]
        total_backward += stats["backward_time"]
        total_samples += stats["samples"]

        if (group_idx + 1) % 20 == 0 or group_idx == num_groups - 1:
            print(
                f"\rGroups: {group_idx + 1}/{num_groups} | "
                f"Updates: {group_idx + 1} | "
                f"Samples: {total_samples:,}",
                end="",
                flush=True,
            )

    print()

    if total_samples != len(train_users):
        raise RuntimeError(
            f"Training coverage mismatch: {total_samples} != {len(train_users)}"
        )

    return {
        "train_loss": float(total_loss),
        "num_batches": num_batches,
        "num_groups": num_groups,
        "optimizer_updates": num_groups,
        "training_samples": total_samples,
        "graph_forward_time": total_forward,
        "batch_training_time": total_batch,
        "graph_backward_time": total_backward,
        "training_time": time.time() - epoch_start,
    }


# ============================================================
# 10. Train or resume one sparsity split
# ============================================================

def train_split(split, validation, ground_truth, eval_users, test, device):
    print("\n" + "#" * 75)
    print(f"STARTING LIGHTGCN SPARSITY EXPERIMENT: {split}")
    print("#" * 75)

    split_seed = SEED
    set_seed(split_seed)

    negative_rng = np.random.default_rng(split_seed)
    permutation_rng = np.random.default_rng(split_seed + 1)

    train = load_interactions(
        SPLIT_ROOT / split / "train.csv",
        f"{split} training",
    )

    assert_no_pair_overlap(train, validation, test)

    train_matrix = build_train_matrix(train)
    adjacency = load_graph(split, device)

    train_users = train.user_idx.to_numpy(dtype=np.int64)
    train_items = train.item_idx.to_numpy(dtype=np.int64)
    positive_keys = np.sort(train_users * N_ITEMS + train_items)

    out = OUTPUT_ROOT / split
    out.mkdir(parents=True, exist_ok=True)

    best_path = out / "best_model.pt"
    last_path = out / "last_checkpoint.pt"
    history_path = out / "training_history.csv"
    config_path = out / "config.json"
    summary_path = out / "summary.json"

    num_batches = int(np.ceil(len(train) / BATCH_SIZE))
    updates_per_epoch = int(np.ceil(num_batches / ACCUMULATION_STEPS))

    config = {
        "model": "LightGCN",
        "experiment_version": "v2",
        "split": split,
        "seed": split_seed,
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "embedding_dim": EMBEDDING_DIM,
        "n_layers": N_LAYERS,
        "aggregation": "Mean",
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "batches_per_epoch": num_batches,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "learning_rate": LEARNING_RATE,
        "regularization": REG_WEIGHT,
        "optimizer": "Adam",
        "loss": "BPR",
        "negative_sampling": "Uniform over split-train-unobserved items",
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "minimum_improvement": MIN_DELTA,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_patience": SCHEDULER_PATIENCE,
        "scheduler_factor": SCHEDULER_FACTOR,
        "min_learning_rate": MIN_LR,
        "evaluation": "Full ranking over all items",
        "top_k": TOP_K,
        "train_interactions": len(train),
        "validation_interactions": len(validation),
        "test_interactions": len(test),
        "graph_file": str(GRAPH_ROOT / split / "normalized_adjacency.npz"),
        "device": str(device),
    }
    atomic_json_save(config, config_path)

    model = LightGCN(N_USERS, N_ITEMS, EMBEDDING_DIM, N_LAYERS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=MIN_LR,
    )

    history = []
    best_ndcg = -1.0
    best_epoch = 0
    best_validation = None

    # Early stopping reference is separate from the raw best checkpoint.
    patience_reference = -1.0
    patience_counter = 0
    start_epoch = 1
    experiment_start = time.time()

    # Resume only from this v2 output directory. This makes browser/session
    # disconnections recoverable without mixing the old v1 experiments.
    if last_path.exists():
        checkpoint = safe_torch_load(last_path, device)

        expected = {
            "split": split,
            "embedding_dim": EMBEDDING_DIM,
            "n_layers": N_LAYERS,
            "accumulation_steps": ACCUMULATION_STEPS,
            "regularization": REG_WEIGHT,
        }
        old_config = checkpoint.get("config", {})

        for key, value in expected.items():
            if old_config.get(key) != value:
                raise ValueError(
                    f"{split} resume config mismatch for {key}: "
                    f"{old_config.get(key)} != {value}"
                )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_ndcg = float(checkpoint["best_ndcg20"])
        best_epoch = int(checkpoint["best_epoch"])
        best_validation = checkpoint["best_validation"]
        patience_reference = float(
            checkpoint.get("patience_reference_ndcg20", best_ndcg)
        )
        patience_counter = int(checkpoint.get("patience_counter", 0))

        restore_rng_states(
            checkpoint, negative_rng, permutation_rng
        )

        if history_path.exists():
            history_df = pd.read_csv(history_path)
            history = history_df.to_dict(orient="records")
            if int(history_df["epoch"].max()) != int(checkpoint["epoch"]):
                raise ValueError(
                    f"{split}: history and checkpoint epoch mismatch"
                )

        print(f"Resuming {split} from epoch {start_epoch}.")

    else:
        print(f"Starting {split} from epoch 1.")

    print(f"Training interactions: {len(train):,}")
    print(f"Validation interactions: {len(validation):,}")
    print(
        f"Training users/items: "
        f"{train.user_idx.nunique():,}/{train.item_idx.nunique():,}"
    )
    print(f"Batches/Epoch: {num_batches}; Updates/Epoch: {updates_per_epoch}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Scheduler patience: {SCHEDULER_PATIENCE}")

    if start_epoch > MAX_EPOCHS:
        print(f"{split} already reached MAX_EPOCHS={MAX_EPOCHS}.")
        return {
            "model": "LightGCN",
            "split": split,
            "train_interactions": len(train),
            "last_epoch": start_epoch - 1,
            "best_epoch": best_epoch,
            "best_validation_ndcg20": best_ndcg,
            "best_validation": best_validation,
            "optimizer_updates_per_epoch": updates_per_epoch,
            "total_optimizer_updates": int(
                sum(x["optimizer_updates"] for x in history)
            ),
            "early_stopping": False,
            "best_checkpoint": str(best_path),
            "history": str(history_path),
        }

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_start = time.time()

        train_stats = train_one_epoch(
            model,
            adjacency,
            optimizer,
            train_users,
            train_items,
            positive_keys,
            negative_rng,
            permutation_rng,
            device,
        )

        val_start = time.time()
        val_metrics = evaluate(
            model,
            adjacency,
            ground_truth,
            eval_users,
            train_matrix,
            device,
        )
        synchronize(device)
        validation_time = time.time() - val_start

        current_ndcg = val_metrics["NDCG@20"]

        # Scheduler uses its own patience (10 epochs).
        scheduler.step(current_ndcg)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        print("\n" + "=" * 70)
        print(f"{split} | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {train_stats['train_loss']:.6f}")

        for key, value in val_metrics.items():
            if key == "users_evaluated":
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")

        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Optimizer Updates: {train_stats['optimizer_updates']}")
        print(f"Training Samples: {train_stats['training_samples']:,}")
        print(f"Graph Forward Time: {train_stats['graph_forward_time']:.2f}s")
        print(f"Graph Backward Time: {train_stats['graph_backward_time']:.2f}s")
        print(f"Batch Training Time: {train_stats['batch_training_time']:.2f}s")
        print(f"Validation Time: {validation_time:.2f}s")
        print(f"Total Epoch Time: {epoch_time:.2f}s")

        memory = gpu_memory()
        if memory:
            print(f"GPU Memory Allocated: {memory['allocated_gb']:.2f} GB")
            print(f"GPU Memory Reserved: {memory['reserved_gb']:.2f} GB")

        # A. Save every raw validation improvement as the actual best model.
        raw_improvement = current_ndcg > best_ndcg
        if raw_improvement:
            best_ndcg = current_ndcg
            best_epoch = epoch
            best_validation = val_metrics
            print(f"New raw best NDCG@20: {best_ndcg:.6f}")

        # B. Early stopping only resets on a significant improvement
        # relative to the last significant-improvement reference.
        significant_improvement = (
            current_ndcg > patience_reference + MIN_DELTA
        )

        if significant_improvement:
            patience_reference = current_ndcg
            patience_counter = 0
            print("Significant validation improvement; patience reset.")
        else:
            patience_counter += 1
            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        record = {
            "split": split,
            "epoch": epoch,
            "train_loss": train_stats["train_loss"],
            "learning_rate": current_lr,
            "optimizer_updates": train_stats["optimizer_updates"],
            "training_samples": train_stats["training_samples"],
            "graph_forward_time": train_stats["graph_forward_time"],
            "graph_backward_time": train_stats["graph_backward_time"],
            "batch_training_time": train_stats["batch_training_time"],
            "validation_time": validation_time,
            "epoch_time": epoch_time,
            "patience_reference_ndcg20": patience_reference,
            "patience_counter": patience_counter,
            **val_metrics,
        }
        history.append(record)

        # Save best checkpoint only when raw NDCG is higher.
        if raw_improvement:
            best_state = capture_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_epoch,
                best_ndcg,
                best_validation,
                patience_reference,
                patience_counter,
                config,
                negative_rng,
                permutation_rng,
            )
            atomic_torch_save(best_state, best_path)

        # Save history and latest resumable state after every epoch.
        atomic_csv_save(pd.DataFrame(history), history_path)

        last_state = capture_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            patience_reference,
            patience_counter,
            config,
            negative_rng,
            permutation_rng,
        )
        atomic_torch_save(last_state, last_path)

        if patience_counter >= PATIENCE:
            print(
                f"Early stopping triggered after "
                f"{PATIENCE} epochs without significant improvement."
            )
            break

    summary = {
        "model": "LightGCN",
        "experiment_version": "v2",
        "split": split,
        "train_interactions": len(train),
        "last_epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "patience_reference_ndcg20": patience_reference,
        "final_patience_counter": patience_counter,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "total_optimizer_updates": int(
            sum(x["optimizer_updates"] for x in history)
        ),
        "total_training_time_seconds": time.time() - experiment_start,
        "early_stopping": patience_counter >= PATIENCE,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": str(history_path),
    }

    atomic_json_save(summary, summary_path)

    print("\n========== SPLIT COMPLETED ==========")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    del model, optimizer, scheduler, adjacency
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ============================================================
# 11. Main
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = get_device()

    validation = load_interactions(
        SPLIT_ROOT / "validation.csv", "Shared validation"
    )
    test = load_interactions(
        SPLIT_ROOT / "test.csv", "Shared test"
    )

    ground_truth, eval_users = prepare_ground_truth(validation)

    print("\n========== LIGHTGCN SPARSITY EXPERIMENT PLAN (V2) ==========")
    print("Splits:", SPLITS)
    print("Shared validation interactions:", len(validation))
    print("Shared test interactions:", len(test))
    print("Validation users:", len(eval_users))
    print("Early stopping patience:", PATIENCE)
    print("Scheduler patience:", SCHEDULER_PATIENCE)
    print("Each split uses its own training interactions and normalized graph.")
    print("Output directory:", OUTPUT_ROOT)

    summaries = []

    for split in SPLITS:
        result = train_split(
            split,
            validation,
            ground_truth,
            eval_users,
            test,
            device,
        )
        summaries.append(result)

        rows = []
        for x in summaries:
            m = x["best_validation"]
            rows.append({
                "model": "LightGCN",
                "split": x["split"],
                "train_interactions": x["train_interactions"],
                "best_epoch": x["best_epoch"],
                "last_epoch": x["last_epoch"],
                "Recall@10": m["Recall@10"],
                "NDCG@10": m["NDCG@10"],
                "Recall@20": m["Recall@20"],
                "NDCG@20": m["NDCG@20"],
                "total_optimizer_updates": x["total_optimizer_updates"],
                "training_time_minutes": (
                    x["total_training_time_seconds"] / 60
                ),
                "early_stopping": x["early_stopping"],
            })

        atomic_csv_save(
            pd.DataFrame(rows),
            OUTPUT_ROOT / "validation_comparison.csv",
        )
        atomic_json_save(
            summaries,
            OUTPUT_ROOT / "all_summaries.json",
        )

    print("\nLIGHTGCN SPARSITY TRAINING V2 COMPLETED.")
    print("Validation comparison:", OUTPUT_ROOT / "validation_comparison.csv")


if __name__ == "__main__":
    main()
