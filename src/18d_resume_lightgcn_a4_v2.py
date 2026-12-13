import json
import random
import shutil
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

START_EPOCH = 41
MAX_EPOCHS = 300

PATIENCE = 10
MIN_DELTA = 1e-4

SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-5

TOP_K = [10, 20]

TRAIN_FILE = "data/splits/standard/train.csv"
VALIDATION_FILE = "data/splits/standard/validation.csv"

GRAPH_FILE = (
    "data/graphs/standard/normalized_adjacency.npz"
)

# Original A4 experiment. These files are read-only inputs.
SOURCE_DIR = Path(
    "experiments/results/lightgcn_accumulation/LG_A4"
)

SOURCE_LAST_CHECKPOINT = SOURCE_DIR / "last_checkpoint.pt"
SOURCE_BEST_CHECKPOINT = SOURCE_DIR / "best_model.pt"
SOURCE_HISTORY = SOURCE_DIR / "training_history.csv"

# Extended experiment has its own directory. The original A4
# files will not be overwritten.
OUTPUT_DIR = Path(
    "experiments/results/lightgcn_accumulation/LG_A4_extended"
)

BEST_CHECKPOINT = OUTPUT_DIR / "best_model.pt"
LAST_CHECKPOINT = OUTPUT_DIR / "last_checkpoint.pt"
HISTORY_FILE = OUTPUT_DIR / "training_history.csv"
CONFIG_FILE = OUTPUT_DIR / "resume_config.json"
SUMMARY_FILE = OUTPUT_DIR / "summary.json"


# ============================================================
# 2. Reproducibility and Device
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


def get_gpu_memory():
    if not torch.cuda.is_available():
        return None

    return {
        "allocated_gb": round(
            torch.cuda.memory_allocated() / 1024**3, 3
        ),
        "reserved_gb": round(
            torch.cuda.memory_reserved() / 1024**3, 3
        )
    }


# ============================================================
# 3. Atomic Saving
# ============================================================

def atomic_torch_save(obj, path):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, temp_path)
    temp_path.replace(path)


def atomic_json_save(obj, path):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)

    temp_path.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp_path, index=False)
    temp_path.replace(path)


# ============================================================
# 4. Load and Validate Data
# ============================================================

def load_data():
    print("\nLoading training data...")

    train = pd.read_csv(
        TRAIN_FILE,
        usecols=["user_idx", "item_idx"],
        dtype={
            "user_idx": np.int32,
            "item_idx": np.int32
        }
    )

    print("Loading validation data...")

    validation = pd.read_csv(
        VALIDATION_FILE,
        usecols=["user_idx", "item_idx"],
        dtype={
            "user_idx": np.int32,
            "item_idx": np.int32
        }
    )

    if train.empty or validation.empty:
        raise ValueError("Training or validation data is empty.")

    if train.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError("Duplicate training pairs detected.")

    if validation.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError("Duplicate validation pairs detected.")

    for name, df in [("Training", train), ("Validation", validation)]:
        if (
            df["user_idx"].min() < 0
            or df["user_idx"].max() >= N_USERS
        ):
            raise ValueError(f"{name}: user index out of bounds.")

        if (
            df["item_idx"].min() < 0
            or df["item_idx"].max() >= N_ITEMS
        ):
            raise ValueError(f"{name}: item index out of bounds.")

    # Verify train-validation pair separation efficiently.
    train_keys = np.sort(
        train["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + train["item_idx"].to_numpy(dtype=np.int64)
    )

    validation_keys = (
        validation["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + validation["item_idx"].to_numpy(dtype=np.int64)
    )

    positions = np.searchsorted(train_keys, validation_keys)
    valid_positions = positions < len(train_keys)

    overlap = np.zeros(len(validation_keys), dtype=bool)
    overlap[valid_positions] = (
        train_keys[positions[valid_positions]]
        == validation_keys[valid_positions]
    )

    if overlap.any():
        raise ValueError("Training-validation interaction leakage detected.")

    print("\n========== DATA SUMMARY ==========")
    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(validation):,}")
    print(f"Train users: {train['user_idx'].nunique():,}")
    print(f"Train items: {train['item_idx'].nunique():,}")

    return train, validation


# ============================================================
# 5. Load Sparse Graph
# ============================================================

def load_graph(device):
    print("\nLoading normalized adjacency matrix...")

    scipy_adj = sp.load_npz(GRAPH_FILE).tocoo()

    expected_shape = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)

    if scipy_adj.shape != expected_shape:
        raise ValueError(
            f"Graph shape mismatch: {scipy_adj.shape}"
        )

    scipy_adj = scipy_adj.astype(np.float32, copy=False)

    if (scipy_adj - scipy_adj.T).nnz != 0:
        raise ValueError("Normalized adjacency is not symmetric.")

    indices = np.vstack([
        scipy_adj.row,
        scipy_adj.col
    ]).astype(np.int64)

    values = scipy_adj.data.astype(np.float32)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected_shape,
        dtype=torch.float32,
        device=device
    ).coalesce()

    print("Graph shape:", tuple(adjacency.shape))
    print(f"Graph NNZ: {adjacency._nnz():,}")
    print("Graph device:", adjacency.device)
    print("Graph dtype:", adjacency.dtype)

    return adjacency


# ============================================================
# 6. Build Training Matrix and Validation Ground Truth
# ============================================================

def build_train_matrix(train):
    matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (
                train["user_idx"].to_numpy(),
                train["item_idx"].to_numpy()
            )
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32
    )

    matrix.eliminate_zeros()

    if matrix.nnz != len(train):
        raise ValueError("Training matrix contains duplicate interactions.")

    return matrix


def prepare_ground_truth(validation):
    ground_truth = {}

    for user, group in validation.groupby("user_idx"):
        ground_truth[int(user)] = set(
            group["item_idx"].astype(int).tolist()
        )

    eval_users = np.array(
        sorted(ground_truth.keys()),
        dtype=np.int64
    )

    return ground_truth, eval_users


# ============================================================
# 7. LightGCN Model
# ============================================================

class LightGCN(nn.Module):

    def __init__(
        self,
        n_users,
        n_items,
        embedding_dim,
        n_layers
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim
        )

        self.item_embedding = nn.Embedding(
            n_items,
            embedding_dim
        )

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def compute_embeddings(self, adjacency):
        user_emb = self.user_embedding.weight
        item_emb = self.item_embedding.weight

        all_emb = torch.cat([user_emb, item_emb], dim=0)
        embeddings = [all_emb]

        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            embeddings.append(all_emb)

        final_emb = torch.stack(embeddings, dim=1).mean(dim=1)

        final_user_emb = final_emb[:self.n_users]
        final_item_emb = final_emb[self.n_users:]

        return final_user_emb, final_item_emb

    def forward(
        self,
        users,
        pos_items,
        neg_items,
        user_emb,
        item_emb
    ):
        batch_user_emb = user_emb[users]
        batch_pos_emb = item_emb[pos_items]
        batch_neg_emb = item_emb[neg_items]

        pos_scores = (batch_user_emb * batch_pos_emb).sum(dim=1)
        neg_scores = (batch_user_emb * batch_neg_emb).sum(dim=1)

        # Initial embeddings are used for L2 regularization.
        ego_user_emb = self.user_embedding(users)
        ego_pos_emb = self.item_embedding(pos_items)
        ego_neg_emb = self.item_embedding(neg_items)

        return (
            pos_scores,
            neg_scores,
            ego_user_emb,
            ego_pos_emb,
            ego_neg_emb
        )


# ============================================================
# 8. Negative Sampling
# ============================================================

def sample_negative_items(users, positive_keys, rng):
    users = np.asarray(users, dtype=np.int64)

    negatives = rng.integers(
        low=0,
        high=N_ITEMS,
        size=len(users),
        dtype=np.int64
    )

    def find_invalid_mask(candidate_items):
        keys = users * N_ITEMS + candidate_items

        positions = np.searchsorted(positive_keys, keys)

        invalid = np.zeros(len(keys), dtype=bool)

        valid_positions = np.flatnonzero(
            positions < len(positive_keys)
        )

        invalid[valid_positions] = (
            positive_keys[positions[valid_positions]]
            == keys[valid_positions]
        )

        return invalid

    invalid = find_invalid_mask(negatives)

    while invalid.any():
        count = int(invalid.sum())

        negatives[invalid] = rng.integers(
            low=0,
            high=N_ITEMS,
            size=count,
            dtype=np.int64
        )

        invalid = find_invalid_mask(negatives)

    return negatives


# ============================================================
# 9. BPR Loss
# ============================================================

def bpr_loss(
    pos_scores,
    neg_scores,
    ego_user_emb,
    ego_pos_emb,
    ego_neg_emb
):
    ranking_loss = -F.logsigmoid(
        pos_scores - neg_scores
    ).mean()

    regularization = (
        ego_user_emb.pow(2).sum(dim=1)
        + ego_pos_emb.pow(2).sum(dim=1)
        + ego_neg_emb.pow(2).sum(dim=1)
    ).mean()

    return ranking_loss + REG_WEIGHT * regularization


# ============================================================
# 10. Full Ranking Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    adjacency,
    ground_truth,
    eval_users,
    train_matrix,
    device
):
    model.eval()

    user_emb, item_emb = model.compute_embeddings(adjacency)

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}

    max_k = max(TOP_K)

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]

        users_tensor = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device
        )

        batch_user_emb = user_emb[users_tensor]
        scores = batch_user_emb @ item_emb.T
        scores = scores.clone()

        # Mask only interactions observed in the training set.
        for row, user in enumerate(batch_users):
            ptr_start = train_matrix.indptr[user]
            ptr_end = train_matrix.indptr[user + 1]

            seen_items = train_matrix.indices[ptr_start:ptr_end]

            if len(seen_items):
                scores[row, seen_items] = -torch.inf

        top_items = torch.topk(
            scores,
            k=max_k,
            dim=1
        ).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            truth = ground_truth[int(user)]
            ranked = top_items[row].tolist()

            for k in TOP_K:
                recommended = ranked[:k]

                hits = [
                    1 if item in truth else 0
                    for item in recommended
                ]

                recall = sum(hits) / len(truth)

                dcg = sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                )

                ideal_length = min(len(truth), k)

                idcg = sum(
                    1 / np.log2(rank + 2)
                    for rank in range(ideal_length)
                )

                ndcg = dcg / idcg if idcg > 0 else 0.0

                recalls[k].append(recall)
                ndcgs[k].append(ndcg)

    results = {
        "users_evaluated": len(eval_users)
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 11. Checkpoint Helpers
# ============================================================

def load_checkpoint(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(path, map_location=device)


def save_checkpoint(path, checkpoint):
    atomic_torch_save(checkpoint, path)


def build_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_epoch,
    best_ndcg,
    best_validation,
    config,
    rng,
    patience_counter,
    patience_reference_ndcg
):
    return {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "config": config,
        "patience_counter": patience_counter,
        "patience_reference_ndcg": patience_reference_ndcg,
        "numpy_rng_state": rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }


def reconstruct_patience_state(history_df, min_delta):
    """Reconstruct the early-stopping reference and counter from history.

    The reference only advances when NDCG improves by more than min_delta.
    Tiny raw improvements therefore do not reset patience, but can still
    be accumulated relative to the last significant reference.
    """
    if history_df.empty or "NDCG@20" not in history_df.columns:
        raise ValueError("Cannot reconstruct patience from empty/incomplete history.")

    scores = history_df.sort_values("epoch")["NDCG@20"].astype(float).tolist()
    reference = scores[0]
    counter = 0

    for score in scores[1:]:
        if score > reference + min_delta:
            reference = score
            counter = 0
        else:
            counter += 1

    return float(reference), int(counter)


# ============================================================
# 12. Resume State Initialization
# ============================================================

def initialize_resume_state(device):
    """
    First run:
        Restore the original LG-A4 Epoch 40 last checkpoint.

    If this script is interrupted and run again:
        Resume from LG_A4_extended/last_checkpoint.pt.

    Original LG_A4 files are never modified.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if LAST_CHECKPOINT.exists():
        resume_path = LAST_CHECKPOINT
        print("\nResuming from the latest extended checkpoint.")
    else:
        resume_path = SOURCE_LAST_CHECKPOINT
        print("\nResuming from the original LG-A4 checkpoint.")

    if not resume_path.exists():
        raise FileNotFoundError(
            f"Missing resume checkpoint: {resume_path}"
        )

    if not SOURCE_BEST_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Missing original best checkpoint: {SOURCE_BEST_CHECKPOINT}"
        )

    if not SOURCE_HISTORY.exists():
        raise FileNotFoundError(
            f"Missing original training history: {SOURCE_HISTORY}"
        )

    checkpoint = load_checkpoint(resume_path, device)

    required_keys = [
        "model_state_dict",
        "optimizer_state_dict",
        "scheduler_state_dict",
        "epoch",
        "best_epoch",
        "best_ndcg20",
        "config"
    ]

    missing = [
        key for key in required_keys
        if key not in checkpoint
    ]

    if missing:
        raise ValueError(
            f"Checkpoint is missing required fields: {missing}"
        )

    old_config = checkpoint["config"]

    # Verify this is the expected A4 configuration.
    expected_config = {
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "embedding_dim": EMBEDDING_DIM,
        "n_layers": N_LAYERS,
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS
    }

    for key, expected in expected_config.items():
        actual = old_config.get(key)

        if actual != expected:
            raise ValueError(
                f"Checkpoint config mismatch for {key}: "
                f"expected {expected}, got {actual}"
            )

    if not np.isclose(
        float(old_config.get("regularization", -1)),
        REG_WEIGHT
    ):
        raise ValueError("Regularization does not match the A4 experiment.")

    if int(checkpoint["epoch"]) != 40 and not LAST_CHECKPOINT.exists():
        raise ValueError(
            "Original A4 checkpoint is not at Epoch 40."
        )

    # Read the original history on first run.
    # On subsequent resume, use the extended history.
    if HISTORY_FILE.exists():
        history_df = pd.read_csv(HISTORY_FILE)
        print("Loaded extended training history.")
    else:
        history_df = pd.read_csv(SOURCE_HISTORY)
        print("Loaded original 40-epoch training history.")

    if "epoch" not in history_df.columns:
        raise ValueError("Training history has no epoch column.")

    history_df = history_df.sort_values("epoch").reset_index(drop=True)
    # If a process stopped between writing the history and checkpoint,
    # discard history rows newer than the last durable checkpoint.
    history_df = history_df[
        history_df["epoch"] <= int(checkpoint["epoch"])
    ].reset_index(drop=True)

    if int(history_df["epoch"].max()) != int(checkpoint["epoch"]):
        raise ValueError(
            "History and checkpoint epochs do not match. "
            f"History ends at {history_df['epoch'].max()}, "
            f"checkpoint epoch is {checkpoint['epoch']}."
        )

    if not BEST_CHECKPOINT.exists():
        shutil.copy2(
            SOURCE_BEST_CHECKPOINT,
            BEST_CHECKPOINT
        )

    # Reconstruct the significant-improvement reference from the complete
    # durable history. This avoids losing patience state across older
    # checkpoints that did not store this field.
    patience_reference, reconstructed_patience = reconstruct_patience_state(
        history_df,
        MIN_DELTA
    )
    checkpoint["patience_reference_ndcg"] = patience_reference
    checkpoint["patience_counter"] = reconstructed_patience

    # If the latest durable checkpoint is also the raw best epoch, its model
    # weights are the true best weights. Synchronize best_model.pt and metadata.
    max_idx = history_df["NDCG@20"].astype(float).idxmax()
    max_row = history_df.loc[max_idx]
    history_best_epoch = int(max_row["epoch"])
    history_best_ndcg = float(max_row["NDCG@20"])

    if history_best_epoch == int(checkpoint["epoch"]):
        checkpoint["best_epoch"] = history_best_epoch
        checkpoint["best_ndcg20"] = history_best_ndcg
        checkpoint["best_validation"] = {
            "users_evaluated": int(max_row["users_evaluated"]),
            "Recall@10": float(max_row["Recall@10"]),
            "NDCG@10": float(max_row["NDCG@10"]),
            "Recall@20": float(max_row["Recall@20"]),
            "NDCG@20": history_best_ndcg
        }
        atomic_torch_save(checkpoint, LAST_CHECKPOINT)
        atomic_torch_save(checkpoint, BEST_CHECKPOINT)
        print(
            "Synchronized best checkpoint to latest raw-best epoch:",
            history_best_epoch,
            f"NDCG@20={history_best_ndcg:.9f}"
        )
    else:
        # Preserve the raw best score recorded in the existing best checkpoint.
        best_ckpt = load_checkpoint(BEST_CHECKPOINT, torch.device("cpu"))
        checkpoint["best_epoch"] = int(best_ckpt.get("best_epoch", checkpoint["best_epoch"]))
        checkpoint["best_ndcg20"] = float(best_ckpt.get("best_ndcg20", checkpoint["best_ndcg20"]))
        checkpoint["best_validation"] = best_ckpt.get("best_validation", checkpoint["best_validation"])
        atomic_torch_save(checkpoint, LAST_CHECKPOINT)

    print(
        "Reconstructed early-stopping state:",
        f"reference={patience_reference:.9f},",
        f"patience={reconstructed_patience}/{PATIENCE}"
    )

    return checkpoint, history_df, resume_path


# ============================================================
# 13. Train One Group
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
    rng,
    device
):
    model.train()

    optimizer.zero_grad(set_to_none=True)

    # One graph forward for this group.
    forward_start = time.time()

    propagated_user_emb, propagated_item_emb = (
        model.compute_embeddings(adjacency)
    )

    synchronize(device)
    forward_time = time.time() - forward_start

    # Detached tensors accumulate gradients from each batch.
    user_emb = (
        propagated_user_emb.detach().requires_grad_(True)
    )

    item_emb = (
        propagated_item_emb.detach().requires_grad_(True)
    )

    group_start = start_batch * BATCH_SIZE

    group_end = min(
        end_batch * BATCH_SIZE,
        len(permutation)
    )

    group_size = group_end - group_start

    if group_size <= 0:
        raise ValueError("Empty training group.")

    group_loss = 0.0

    batch_start_time = time.time()

    for batch_idx in range(start_batch, end_batch):
        start = batch_idx * BATCH_SIZE

        end = min(
            start + BATCH_SIZE,
            len(permutation)
        )

        indices = permutation[start:end]

        batch_users = train_users[indices]
        batch_pos = train_items[indices]

        batch_neg = sample_negative_items(
            batch_users,
            positive_keys,
            rng
        )

        users_tensor = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device
        )

        pos_tensor = torch.as_tensor(
            batch_pos,
            dtype=torch.long,
            device=device
        )

        neg_tensor = torch.as_tensor(
            batch_neg,
            dtype=torch.long,
            device=device
        )

        (
            pos_scores,
            neg_scores,
            ego_user_emb,
            ego_pos_emb,
            ego_neg_emb
        ) = model(
            users_tensor,
            pos_tensor,
            neg_tensor,
            user_emb,
            item_emb
        )

        batch_loss = bpr_loss(
            pos_scores,
            neg_scores,
            ego_user_emb,
            ego_pos_emb,
            ego_neg_emb
        )

        batch_weight = len(indices) / group_size

        weighted_loss = batch_loss * batch_weight

        # Backward through this batch only.
        weighted_loss.backward()

        group_loss += batch_loss.item() * batch_weight

        del (
            users_tensor,
            pos_tensor,
            neg_tensor,
            pos_scores,
            neg_scores,
            ego_user_emb,
            ego_pos_emb,
            ego_neg_emb,
            batch_loss,
            weighted_loss
        )

    synchronize(device)
    batch_time = time.time() - batch_start_time

    # One backward through graph propagation.
    backward_start = time.time()

    if user_emb.grad is None or item_emb.grad is None:
        raise RuntimeError(
            "Embedding gradients were not accumulated."
        )

    torch.autograd.backward(
        tensors=[
            propagated_user_emb,
            propagated_item_emb
        ],
        grad_tensors=[
            user_emb.grad,
            item_emb.grad
        ]
    )

    synchronize(device)
    backward_time = time.time() - backward_start

    # One Adam update.
    optimizer.step()

    del (
        propagated_user_emb,
        propagated_item_emb,
        user_emb,
        item_emb
    )

    return {
        "loss": float(group_loss),
        "forward_time": forward_time,
        "batch_time": batch_time,
        "backward_time": backward_time,
        "samples": group_size,
        "batches": end_batch - start_batch
    }


# ============================================================
# 14. Train One Epoch
# ============================================================

def train_one_epoch(
    model,
    adjacency,
    optimizer,
    train_users,
    train_items,
    positive_keys,
    rng,
    device
):
    epoch_start = time.time()

    permutation = rng.permutation(len(train_users))

    num_batches = int(
        np.ceil(len(permutation) / BATCH_SIZE)
    )

    num_groups = int(
        np.ceil(num_batches / ACCUMULATION_STEPS)
    )

    total_loss = 0.0
    total_forward = 0.0
    total_batch = 0.0
    total_backward = 0.0
    total_samples = 0

    for group_idx in range(num_groups):
        start_batch = group_idx * ACCUMULATION_STEPS

        end_batch = min(
            start_batch + ACCUMULATION_STEPS,
            num_batches
        )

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
            rng=rng,
            device=device
        )

        total_loss += (
            stats["loss"] * stats["samples"] / len(train_users)
        )

        total_forward += stats["forward_time"]
        total_batch += stats["batch_time"]
        total_backward += stats["backward_time"]
        total_samples += stats["samples"]

        if (
            (group_idx + 1) % 20 == 0
            or group_idx == num_groups - 1
        ):
            print(
                f"\rGroups: {group_idx + 1}/{num_groups} | "
                f"Updates: {group_idx + 1} | "
                f"Samples: {total_samples:,}",
                end="",
                flush=True
            )

    print()

    if total_samples != len(train_users):
        raise RuntimeError(
            f"Training coverage mismatch: "
            f"{total_samples} != {len(train_users)}"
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
        "training_time": time.time() - epoch_start
    }


# ============================================================
# 15. Resume Training
# ============================================================

def resume_training():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()

    # Load the original data and graph.
    train, validation = load_data()

    train_matrix = build_train_matrix(train)

    adjacency = load_graph(device)

    ground_truth, eval_users = prepare_ground_truth(validation)

    train_users = train["user_idx"].to_numpy(dtype=np.int64)
    train_items = train["item_idx"].to_numpy(dtype=np.int64)

    positive_keys = np.sort(
        train_users * N_ITEMS + train_items
    )

    print(
        f"\nPositive pair keys prepared: {len(positive_keys):,}"
    )

    # --------------------------------------------------------
    # Load checkpoint and history.
    # --------------------------------------------------------

    checkpoint, history_df, resume_path = (
        initialize_resume_state(device)
    )

    start_epoch = int(checkpoint["epoch"]) + 1

    if start_epoch > MAX_EPOCHS:
        print(
            f"Training already reached epoch {MAX_EPOCHS}. "
            "Nothing to resume."
        )
        return

    print("\n========== RESUME INFORMATION ==========")

    print("Checkpoint:", resume_path)

    print("Last completed epoch:", checkpoint["epoch"])

    print("Next epoch:", start_epoch)

    print("Target maximum epoch:", MAX_EPOCHS)

    print("Previous best epoch:", checkpoint["best_epoch"])

    print(
        "Previous best Validation NDCG@20:",
        f"{checkpoint['best_ndcg20']:.6f}"
    )

    # --------------------------------------------------------
    # Restore model, optimizer and scheduler.
    # --------------------------------------------------------

    model = LightGCN(
        N_USERS,
        N_ITEMS,
        EMBEDDING_DIM,
        N_LAYERS
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=MIN_LR
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    print("\nModel weights restored.")
    print("Adam optimizer state restored.")
    print("Learning rate scheduler state restored.")

    # --------------------------------------------------------
    # Restore or initialize RNG state.
    # --------------------------------------------------------

    if "numpy_rng_state" in checkpoint:
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint["numpy_rng_state"]
        print("NumPy RNG state restored.")
    else:
        # The original A4 checkpoint did not store NumPy RNG state.
        # Use a deterministic continuation stream for epochs 41 onward.
        rng = np.random.default_rng(SEED + int(checkpoint["epoch"]))
        print(
            "Original checkpoint has no NumPy RNG state. "
            "Using deterministic continuation seed:",
            SEED + int(checkpoint["epoch"])
        )

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

    if (
        torch.cuda.is_available()
        and checkpoint.get("cuda_rng_state") is not None
    ):
        cuda_rng_states = checkpoint["cuda_rng_state"]
        cuda_rng_states = [
            state.detach().cpu().to(torch.uint8)
            for state in cuda_rng_states
        ]
        torch.cuda.set_rng_state_all(cuda_rng_states)
        print("CUDA RNG state restored.")

    # --------------------------------------------------------
    # Resume best model state.
    # --------------------------------------------------------

    best_epoch = int(checkpoint["best_epoch"])
    best_ndcg = float(checkpoint["best_ndcg20"])
    best_validation = checkpoint["best_validation"]

    # Preserve historical best checkpoint separately.
    if not BEST_CHECKPOINT.exists():
        shutil.copy2(
            SOURCE_BEST_CHECKPOINT,
            BEST_CHECKPOINT
        )

    # Existing history contains epochs 1-40, or prior resumed epochs.
    history = history_df.to_dict(orient="records")

    # Continue early-stopping patience when resuming an extended run.
    # The original Epoch-40 checkpoint has no counter; Epoch 40 was
    # also its best epoch, so the initial counter is correctly zero.
    patience_reference_ndcg = float(
        checkpoint.get("patience_reference_ndcg", best_ndcg)
    )
    patience_counter = int(checkpoint.get("patience_counter", 0))

    # --------------------------------------------------------
    # Resume configuration.
    # --------------------------------------------------------

    config = dict(checkpoint["config"])

    config.update({

        "experiment": "LG_A4_extended",

        "resume_from_epoch": int(checkpoint["epoch"]),

        "start_epoch": start_epoch,

        "maximum_total_epochs": MAX_EPOCHS,
        "checkpoint_selection": "Save every raw NDCG@20 improvement",
        "early_stopping_reference": "Last significant improvement by MIN_DELTA",

        "accumulation_steps": ACCUMULATION_STEPS,

        "regularization": REG_WEIGHT,

        "optimizer_state_restored": True,

        "scheduler_state_restored": True,

        "training_strategy": (
            "Grouped gradient accumulation; "
            "resume from saved model, Adam and scheduler states"
        ),

        "early_stopping_patience": PATIENCE,

        "minimum_improvement": MIN_DELTA,

        "device": str(device)
    })

    atomic_json_save(
        config,
        CONFIG_FILE
    )

    print("\n========== EXTENDED TRAINING CONFIGURATION ==========")

    print(json.dumps(
        config,
        indent=4,
        ensure_ascii=False
    ))

    # --------------------------------------------------------
    # Epoch loop: continue from the next epoch.
    # --------------------------------------------------------

    experiment_start = time.time()

    for epoch in range(start_epoch, MAX_EPOCHS + 1):

        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            adjacency=adjacency,
            optimizer=optimizer,
            train_users=train_users,
            train_items=train_items,
            positive_keys=positive_keys,
            rng=rng,
            device=device
        )

        # Validation.
        validation_start = time.time()

        validation_metrics = evaluate(
            model,
            adjacency,
            ground_truth,
            eval_users,
            train_matrix,
            device
        )

        synchronize(device)

        validation_time = time.time() - validation_start

        current_ndcg = validation_metrics["NDCG@20"]

        scheduler.step(current_ndcg)

        current_lr = optimizer.param_groups[0]["lr"]

        total_epoch_time = time.time() - epoch_start

        # ----------------------------------------------------
        # Print epoch results.
        # ----------------------------------------------------

        print("\n" + "=" * 70)

        print(f"LG_A4_EXTENDED | Epoch {epoch}/{MAX_EPOCHS}")

        print(f"Training Loss: {train_stats['train_loss']:.6f}")

        for key, value in validation_metrics.items():

            if key == "users_evaluated":
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")

        print(f"Learning Rate: {current_lr:.7f}")

        print(
            f"Optimizer Updates: "
            f"{train_stats['optimizer_updates']}"
        )

        print(
            f"Training Samples: "
            f"{train_stats['training_samples']:,}"
        )

        print(
            f"Graph Forward Time: "
            f"{train_stats['graph_forward_time']:.2f}s"
        )

        print(
            f"Graph Backward Time: "
            f"{train_stats['graph_backward_time']:.2f}s"
        )

        print(
            f"Batch Training Time: "
            f"{train_stats['batch_training_time']:.2f}s"
        )

        print(f"Validation Time: {validation_time:.2f}s")

        print(f"Total Epoch Time: {total_epoch_time:.2f}s")

        memory = get_gpu_memory()

        if memory is not None:
            print(
                f"GPU Memory Allocated: "
                f"{memory['allocated_gb']:.2f} GB"
            )

            print(
                f"GPU Memory Reserved: "
                f"{memory['reserved_gb']:.2f} GB"
            )

        # ----------------------------------------------------
        # Record history.
        # ----------------------------------------------------

        record = {

            "experiment": "LG_A4_extended",

            "accumulation_steps": ACCUMULATION_STEPS,

            "regularization": REG_WEIGHT,

            "epoch": epoch,

            "train_loss": train_stats["train_loss"],

            "learning_rate": current_lr,

            "optimizer_updates": (
                train_stats["optimizer_updates"]
            ),

            "training_samples": (
                train_stats["training_samples"]
            ),

            "graph_forward_time": (
                train_stats["graph_forward_time"]
            ),

            "graph_backward_time": (
                train_stats["graph_backward_time"]
            ),

            "batch_training_time": (
                train_stats["batch_training_time"]
            ),

            "validation_time": validation_time,

            "epoch_time": total_epoch_time,

            **validation_metrics
        }

        history.append(record)

        # ----------------------------------------------------
        # Update best checkpoint.
        # ----------------------------------------------------

        # ----------------------------------------------------
        # 1. Always save the actual raw-best model.
        # MIN_DELTA must NOT prevent a true metric maximum from
        # becoming the best checkpoint.
        # ----------------------------------------------------

        raw_improvement = current_ndcg > best_ndcg

        if raw_improvement:

            best_ndcg = current_ndcg
            best_epoch = epoch
            best_validation = validation_metrics

            best_checkpoint_data = build_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_epoch,
                best_ndcg,
                best_validation,
                config,
                rng,
                patience_counter,
                patience_reference_ndcg
            )

            save_checkpoint(
                BEST_CHECKPOINT,
                best_checkpoint_data
            )

            print(
                f"New raw-best checkpoint saved. "
                f"Validation NDCG@20: {best_ndcg:.9f}"
            )

        # ----------------------------------------------------
        # 2. MIN_DELTA controls only early-stopping patience.
        # Compare against the last significant-improvement
        # reference, not the latest raw-best score. This allows
        # multiple small gains to accumulate into a significant gain.
        # ----------------------------------------------------

        if current_ndcg > patience_reference_ndcg + MIN_DELTA:

            patience_reference_ndcg = current_ndcg
            patience_counter = 0

            print(
                "Significant validation improvement. "
                f"Patience reset; reference={patience_reference_ndcg:.9f}"
            )

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # ----------------------------------------------------
        # Save history and last checkpoint after every epoch.
        # ----------------------------------------------------

        history_df = pd.DataFrame(history)

        atomic_csv_save(
            history_df,
            HISTORY_FILE
        )

        last_checkpoint_data = build_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            config,
            rng,
            patience_counter,
            patience_reference_ndcg
        )

        save_checkpoint(
            LAST_CHECKPOINT,
            last_checkpoint_data
        )

        # ----------------------------------------------------
        # Early stopping.
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # Final summary.
    # --------------------------------------------------------

    total_time = time.time() - experiment_start

    summary = {

        "experiment": "LG_A4_extended",

        "source_experiment": "LG_A4",

        "resume_from_epoch": int(checkpoint["epoch"]),

        "last_epoch": int(epoch),

        "best_epoch": int(best_epoch),

        "accumulation_steps": ACCUMULATION_STEPS,

        "regularization": REG_WEIGHT,

        "best_validation_ndcg20": float(best_ndcg),

        "best_validation": best_validation,

        "patience_reference_ndcg20": float(patience_reference_ndcg),

        "final_patience_counter": int(patience_counter),

        "additional_training_time_seconds": total_time,

        "total_optimizer_updates_in_extension": int(
            sum(
                x["optimizer_updates"]
                for x in history
                if int(x["epoch"]) > int(checkpoint["epoch"])
            )
        ),

        "early_stopping": (
            patience_counter >= PATIENCE
        ),

        "best_checkpoint": str(BEST_CHECKPOINT),

        "last_checkpoint": str(LAST_CHECKPOINT),

        "history": str(HISTORY_FILE)
    }

    atomic_json_save(
        summary,
        SUMMARY_FILE
    )

    print("\n========== LG-A4 EXTENDED TRAINING COMPLETED ==========")

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\nOriginal LG_A4 directory was not modified.")

    print("Extended results saved to:", OUTPUT_DIR)


# ============================================================
# 16. Entry Point
# ============================================================

if __name__ == "__main__":
    resume_training()
