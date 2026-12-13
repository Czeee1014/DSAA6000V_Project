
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
# 1. Global Configuration
# ============================================================

SEED = 42

N_USERS = 68403
N_ITEMS = 10050

EMBEDDING_DIM = 64
N_LAYERS = 3

BATCH_SIZE = 4096
ACCUMULATION_STEPS = 8

EVAL_BATCH_SIZE = 128

LEARNING_RATE = 0.001

MAX_EPOCHS = 60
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

OUTPUT_DIR = Path(
    "experiments/results/lightgcn_tuning"
)

REGULARIZATION_EXPERIMENTS = {
    "LG_R1_1e-4": 1e-4,
    "LG_R2_5e-4": 5e-4,
    "LG_R3_1e-3": 1e-3
}


# ============================================================
# 2. Reproducibility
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

        print(
            "CUDA available:",
            torch.cuda.get_device_name(0)
        )

    else:

        device = torch.device("cpu")

        print("CUDA unavailable. Using CPU.")

    return device


def get_gpu_memory():

    if not torch.cuda.is_available():
        return None

    return {

        "allocated_gb": round(
            torch.cuda.memory_allocated() / 1024**3,
            3
        ),

        "reserved_gb": round(
            torch.cuda.memory_reserved() / 1024**3,
            3
        )
    }


# ============================================================
# 3. Load Data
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

        raise ValueError("Empty training or validation data.")

    if train.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError("Duplicate training pairs detected.")

    if validation.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError("Duplicate validation pairs detected.")

    if (
        train["user_idx"].min() < 0 or
        train["user_idx"].max() >= N_USERS
    ):

        raise ValueError("Invalid training user indices.")

    if (
        train["item_idx"].min() < 0 or
        train["item_idx"].max() >= N_ITEMS
    ):

        raise ValueError("Invalid training item indices.")

    if (
        validation["user_idx"].min() < 0 or
        validation["user_idx"].max() >= N_USERS
    ):

        raise ValueError("Invalid validation user indices.")

    if (
        validation["item_idx"].min() < 0 or
        validation["item_idx"].max() >= N_ITEMS
    ):

        raise ValueError("Invalid validation item indices.")

    # Confirm no train-validation overlap.
    train_keys = np.sort(
        train["user_idx"].to_numpy(dtype=np.int64)
        * N_ITEMS
        + train["item_idx"].to_numpy(dtype=np.int64)
    )

    validation_keys = (
        validation["user_idx"].to_numpy(dtype=np.int64)
        * N_ITEMS
        + validation["item_idx"].to_numpy(dtype=np.int64)
    )

    positions = np.searchsorted(
        train_keys,
        validation_keys
    )

    valid_positions = positions < len(train_keys)

    overlap = np.zeros(
        len(validation_keys),
        dtype=bool
    )

    overlap[valid_positions] = (
        train_keys[positions[valid_positions]]
        == validation_keys[valid_positions]
    )

    if overlap.any():

        raise ValueError(
            "Training-validation interaction leakage detected."
        )

    print("\n========== DATA SUMMARY ==========")

    print(f"Train interactions: {len(train):,}")

    print(f"Validation interactions: {len(validation):,}")

    print(f"Train users: {train['user_idx'].nunique():,}")

    print(f"Train items: {train['item_idx'].nunique():,}")

    return train, validation


# ============================================================
# 4. Load Sparse Graph
# ============================================================

def load_graph(device):

    print("\nLoading normalized adjacency matrix...")

    scipy_adj = sp.load_npz(
        GRAPH_FILE
    ).tocoo()

    expected_shape = (
        N_USERS + N_ITEMS,
        N_USERS + N_ITEMS
    )

    if scipy_adj.shape != expected_shape:

        raise ValueError(
            f"Graph shape mismatch: {scipy_adj.shape}"
        )

    scipy_adj = scipy_adj.astype(
        np.float32,
        copy=False
    )

    difference = scipy_adj - scipy_adj.T

    if difference.nnz != 0:

        raise ValueError(
            "Normalized adjacency is not symmetric."
        )

    indices = np.vstack([
        scipy_adj.row,
        scipy_adj.col
    ]).astype(np.int64)

    values = scipy_adj.data.astype(
        np.float32
    )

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

    return adjacency


# ============================================================
# 5. Build Training Matrix
# ============================================================

def build_train_matrix(train):

    matrix = sp.csr_matrix(
        (
            np.ones(
                len(train),
                dtype=np.float32
            ),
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

        raise ValueError(
            "Training matrix contains duplicate interactions."
        )

    return matrix


# ============================================================
# 6. LightGCN Model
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

        nn.init.normal_(
            self.user_embedding.weight,
            std=0.01
        )

        nn.init.normal_(
            self.item_embedding.weight,
            std=0.01
        )

    def compute_embeddings(self, adjacency):

        user_emb = self.user_embedding.weight

        item_emb = self.item_embedding.weight

        all_emb = torch.cat(
            [user_emb, item_emb],
            dim=0
        )

        embeddings = [all_emb]

        for layer in range(self.n_layers):

            all_emb = torch.sparse.mm(
                adjacency,
                all_emb
            )

            embeddings.append(all_emb)

        # Mean aggregation of layers 0, 1, 2, 3.
        final_emb = torch.stack(
            embeddings,
            dim=1
        ).mean(dim=1)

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

        pos_scores = (
            batch_user_emb * batch_pos_emb
        ).sum(dim=1)

        neg_scores = (
            batch_user_emb * batch_neg_emb
        ).sum(dim=1)

        # Initial embeddings for regularization.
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
# 7. Negative Sampling
# ============================================================

def sample_negative_items(
    users,
    positive_keys,
    rng
):

    users = np.asarray(
        users,
        dtype=np.int64
    )

    negatives = rng.integers(
        low=0,
        high=N_ITEMS,
        size=len(users),
        dtype=np.int64
    )

    def find_invalid_mask(candidate_items):

        keys = (
            users * N_ITEMS +
            candidate_items
        )

        positions = np.searchsorted(
            positive_keys,
            keys
        )

        invalid = np.zeros(
            len(keys),
            dtype=bool
        )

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
# 8. BPR Loss
# ============================================================

def bpr_loss(
    pos_scores,
    neg_scores,
    ego_user_emb,
    ego_pos_emb,
    ego_neg_emb,
    reg_weight
):

    ranking_loss = -F.logsigmoid(
        pos_scores - neg_scores
    ).mean()

    regularization = (
        ego_user_emb.pow(2).sum(dim=1) +
        ego_pos_emb.pow(2).sum(dim=1) +
        ego_neg_emb.pow(2).sum(dim=1)
    ).mean()

    return (
        ranking_loss +
        reg_weight * regularization
    )


# ============================================================
# 9. Prepare Validation Ground Truth
# ============================================================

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

    user_emb, item_emb = model.compute_embeddings(
        adjacency
    )

    recalls = {
        k: []
        for k in TOP_K
    }

    ndcgs = {
        k: []
        for k in TOP_K
    }

    max_k = max(TOP_K)

    for start in range(
        0,
        len(eval_users),
        EVAL_BATCH_SIZE
    ):

        batch_users = eval_users[
            start:start + EVAL_BATCH_SIZE
        ]

        users_tensor = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device
        )

        batch_user_emb = user_emb[users_tensor]

        scores = batch_user_emb @ item_emb.T

        scores = scores.clone()

        # Mask training interactions.
        for row, user in enumerate(batch_users):

            start_ptr = train_matrix.indptr[user]

            end_ptr = train_matrix.indptr[user + 1]

            seen_items = train_matrix.indices[
                start_ptr:end_ptr
            ]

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

                recall = (
                    sum(hits) / len(truth)
                )

                dcg = sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                )

                ideal_length = min(
                    len(truth),
                    k
                )

                idcg = sum(
                    1 / np.log2(rank + 2)
                    for rank in range(ideal_length)
                )

                ndcg = (
                    dcg / idcg
                    if idcg > 0 else 0.0
                )

                recalls[k].append(recall)

                ndcgs[k].append(ndcg)

    results = {
        "users_evaluated": len(eval_users)
    }

    for k in TOP_K:

        results[f"Recall@{k}"] = float(
            np.mean(recalls[k])
        )

        results[f"NDCG@{k}"] = float(
            np.mean(ndcgs[k])
        )

    return results


# ============================================================
# 11. Train One Group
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
    device,
    reg_weight
):

    model.train()

    optimizer.zero_grad(set_to_none=True)

    # --------------------------------------------------------
    # Graph Forward: once per group
    # --------------------------------------------------------

    forward_start = time.time()

    propagated_user_emb, propagated_item_emb = (
        model.compute_embeddings(adjacency)
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    forward_time = time.time() - forward_start

    # --------------------------------------------------------
    # Detached embedding gradient accumulators
    # --------------------------------------------------------

    user_emb = (
        propagated_user_emb
        .detach()
        .requires_grad_(True)
    )

    item_emb = (
        propagated_item_emb
        .detach()
        .requires_grad_(True)
    )

    group_start = start_batch * BATCH_SIZE

    group_end = min(
        end_batch * BATCH_SIZE,
        len(permutation)
    )

    group_size = group_end - group_start

    if group_size <= 0:
        raise ValueError("Empty group.")

    group_loss = 0.0

    batch_start_time = time.time()

    # --------------------------------------------------------
    # Batch-wise BPR gradient accumulation
    # --------------------------------------------------------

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
            ego_neg_emb,
            reg_weight
        )

        # Correct weighting within the current group.
        batch_weight = (
            len(indices) / group_size
        )

        weighted_loss = (
            batch_loss * batch_weight
        )

        # Accumulate gradients on detached embeddings.
        weighted_loss.backward()

        group_loss += (
            batch_loss.item() * batch_weight
        )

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

    if device.type == "cuda":
        torch.cuda.synchronize()

    batch_time = time.time() - batch_start_time

    # --------------------------------------------------------
    # Graph Backward: once per group
    # --------------------------------------------------------

    backward_start = time.time()

    if (
        user_emb.grad is None or
        item_emb.grad is None
    ):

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

    if device.type == "cuda":
        torch.cuda.synchronize()

    backward_time = time.time() - backward_start

    # --------------------------------------------------------
    # Adam Update
    # --------------------------------------------------------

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

        "samples": group_size
    }


# ============================================================
# 12. Train One Epoch
# ============================================================

def train_one_epoch(
    model,
    adjacency,
    optimizer,
    train_users,
    train_items,
    positive_keys,
    rng,
    device,
    reg_weight
):

    epoch_start = time.time()

    permutation = rng.permutation(
        len(train_users)
    )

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

    # --------------------------------------------------------
    # Grouped training
    # --------------------------------------------------------

    for group_idx in range(num_groups):

        start_batch = (
            group_idx * ACCUMULATION_STEPS
        )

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
            device=device,
            reg_weight=reg_weight
        )

        total_loss += (
            stats["loss"] *
            stats["samples"] /
            len(train_users)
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
            "Training sample coverage mismatch."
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
# 13. Save Checkpoint
# ============================================================

def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_epoch,
    best_ndcg,
    best_validation,
    config
):

    torch.save(
        {

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "scheduler_state_dict": scheduler.state_dict(),

            "epoch": epoch,

            "best_epoch": best_epoch,

            "best_ndcg20": best_ndcg,

            "best_validation": best_validation,

            "config": config

        },
        path
    )


# ============================================================
# 14. Run One Regularization Experiment
# ============================================================

def run_experiment(
    experiment_name,
    reg_weight,
    train,
    validation,
    train_matrix,
    adjacency,
    ground_truth,
    eval_users,
    device
):

    print("\n" + "#" * 70)

    print(f"STARTING EXPERIMENT: {experiment_name}")

    print(f"REG_WEIGHT: {reg_weight}")

    print("#" * 70)

    # Same initialization and sampling seed for each trial.
    set_seed(SEED)

    rng = np.random.default_rng(SEED)

    experiment_dir = (
        OUTPUT_DIR / experiment_name
    )

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_checkpoint = (
        experiment_dir / "best_model.pt"
    )

    last_checkpoint = (
        experiment_dir / "last_checkpoint.pt"
    )

    history_file = (
        experiment_dir / "training_history.csv"
    )

    config_file = (
        experiment_dir / "config.json"
    )

    # --------------------------------------------------------
    # Training arrays
    # --------------------------------------------------------

    train_users = train["user_idx"].to_numpy(
        dtype=np.int64
    )

    train_items = train["item_idx"].to_numpy(
        dtype=np.int64
    )

    positive_keys = np.sort(
        train_users * N_ITEMS + train_items
    )

    # --------------------------------------------------------
    # Initialize model
    # --------------------------------------------------------

    model = LightGCN(
        N_USERS,
        N_ITEMS,
        EMBEDDING_DIM,
        N_LAYERS
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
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

    num_batches = int(
        np.ceil(len(train_users) / BATCH_SIZE)
    )

    updates_per_epoch = int(
        np.ceil(num_batches / ACCUMULATION_STEPS)
    )

    config = {

        "model": "LightGCN",

        "experiment": experiment_name,

        "seed": SEED,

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

        "regularization": reg_weight,

        "optimizer": "Adam",

        "loss": "BPR",

        "negative_sampling": (
            "Uniform over train-unobserved items"
        ),

        "training_strategy": (
            "Grouped gradient accumulation"
        ),

        "max_epochs": MAX_EPOCHS,

        "early_stopping_patience": PATIENCE,

        "minimum_improvement": MIN_DELTA,

        "scheduler": "ReduceLROnPlateau",

        "scheduler_patience": SCHEDULER_PATIENCE,

        "scheduler_factor": SCHEDULER_FACTOR,

        "min_learning_rate": MIN_LR,

        "evaluation": "Full ranking",

        "top_k": TOP_K,

        "device": str(device)
    }

    with open(
        config_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    history = []

    best_ndcg = -1.0

    best_epoch = 0

    best_validation = None

    patience_counter = 0

    experiment_start = time.time()

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.time()

        # Training.
        train_stats = train_one_epoch(
            model=model,
            adjacency=adjacency,
            optimizer=optimizer,
            train_users=train_users,
            train_items=train_items,
            positive_keys=positive_keys,
            rng=rng,
            device=device,
            reg_weight=reg_weight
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

        if device.type == "cuda":
            torch.cuda.synchronize()

        validation_time = (
            time.time() - validation_start
        )

        current_ndcg = validation_metrics["NDCG@20"]

        scheduler.step(current_ndcg)

        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print("\n" + "=" * 65)

        print(
            f"{experiment_name} | "
            f"Epoch {epoch}/{MAX_EPOCHS}"
        )

        print(
            f"Regularization: {reg_weight:.1e}"
        )

        print(
            f"Training Loss: "
            f"{train_stats['train_loss']:.6f}"
        )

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

        print(
            f"Validation Time: "
            f"{validation_time:.2f}s"
        )

        print(f"Total Epoch Time: {epoch_time:.2f}s")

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
        # Save history
        # ----------------------------------------------------

        record = {

            "experiment": experiment_name,

            "regularization": reg_weight,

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

            "epoch_time": epoch_time,

            **validation_metrics
        }

        history.append(record)

        # ----------------------------------------------------
        # Save best checkpoint
        # ----------------------------------------------------

        if current_ndcg > best_ndcg + MIN_DELTA:

            best_ndcg = current_ndcg

            best_epoch = epoch

            best_validation = validation_metrics

            patience_counter = 0

            save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                scheduler,
                epoch,
                best_epoch,
                best_ndcg,
                best_validation,
                config
            )

            print(
                f"New best checkpoint saved. "
                f"NDCG@20: {best_ndcg:.6f}"
            )

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save complete history after every epoch.
        pd.DataFrame(history).to_csv(
            history_file,
            index=False
        )

        # Save latest checkpoint after every epoch.
        save_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            config
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # Experiment summary
    # --------------------------------------------------------

    total_time = time.time() - experiment_start

    summary = {

        "experiment": experiment_name,

        "regularization": reg_weight,

        "best_epoch": best_epoch,

        "last_epoch": epoch,

        "best_validation_ndcg20": best_ndcg,

        "best_validation": best_validation,

        "total_training_time_seconds": total_time,

        "early_stopping": (
            patience_counter >= PATIENCE
        ),

        "checkpoint": str(best_checkpoint),

        "history": str(history_file)
    }

    with open(
        experiment_dir / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== EXPERIMENT COMPLETED ==========")

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    # Release model and optimizer before next experiment.
    del model
    del optimizer
    del scheduler

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

    return summary


# ============================================================
# 15. Main Experiment Runner
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = get_device()

    # Load shared data once.
    train, validation = load_data()

    train_matrix = build_train_matrix(train)

    adjacency = load_graph(device)

    ground_truth, eval_users = prepare_ground_truth(
        validation
    )

    print("\n========== EXPLORATION PLAN ==========")

    print(f"Number of experiments: {len(REGULARIZATION_EXPERIMENTS)}")

    print(f"Maximum epochs per experiment: {MAX_EPOCHS}")

    print(f"Batch size: {BATCH_SIZE}")

    print(f"Accumulation steps: {ACCUMULATION_STEPS}")

    print(
        f"Optimizer updates per epoch: "
        f"{int(np.ceil(np.ceil(len(train) / BATCH_SIZE) / ACCUMULATION_STEPS))}"
    )

    for name, reg in REGULARIZATION_EXPERIMENTS.items():

        print(f"{name}: REG_WEIGHT={reg}")

    all_summaries = []

    # --------------------------------------------------------
    # Run experiments sequentially
    # --------------------------------------------------------

    for experiment_name, reg_weight in (
        REGULARIZATION_EXPERIMENTS.items()
    ):

        summary = run_experiment(
            experiment_name=experiment_name,
            reg_weight=reg_weight,
            train=train,
            validation=validation,
            train_matrix=train_matrix,
            adjacency=adjacency,
            ground_truth=ground_truth,
            eval_users=eval_users,
            device=device
        )

        all_summaries.append(summary)

        # Save overall results after each experiment.
        summary_df = pd.DataFrame([
            {
                "experiment": x["experiment"],
                "regularization": x["regularization"],
                "best_epoch": x["best_epoch"],
                "last_epoch": x["last_epoch"],
                "Recall@10": x["best_validation"]["Recall@10"],
                "NDCG@10": x["best_validation"]["NDCG@10"],
                "Recall@20": x["best_validation"]["Recall@20"],
                "NDCG@20": x["best_validation"]["NDCG@20"],
                "training_time_minutes": (
                    x["total_training_time_seconds"] / 60
                )
            }
            for x in all_summaries
        ])

        summary_df.to_csv(
            OUTPUT_DIR / "comparison.csv",
            index=False
        )

        with open(
            OUTPUT_DIR / "comparison.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                all_summaries,
                f,
                indent=4,
                ensure_ascii=False
            )

    # --------------------------------------------------------
    # Final comparison
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("REGULARIZATION EXPLORATION COMPLETED")

    print("=" * 75)

    comparison = pd.read_csv(
        OUTPUT_DIR / "comparison.csv"
    )

    comparison = comparison.sort_values(
        "NDCG@20",
        ascending=False
    )

    print(
        comparison.to_string(index=False)
    )

    best_result = comparison.iloc[0]

    print("\nBest regularization setting:")

    print(
        f"{best_result['experiment']} "
        f"(REG_WEIGHT={best_result['regularization']})"
    )

    print(
        f"Validation NDCG@20: "
        f"{best_result['NDCG@20']:.6f}"
    )

    print("\nNo test data was used.")

    print("All experiment results have been saved.")


# ============================================================
# 16. Entry Point
# ============================================================

if __name__ == "__main__":

    main()
