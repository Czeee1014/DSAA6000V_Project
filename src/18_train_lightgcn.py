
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
ACCUMULATION_STEPS = 8

EVAL_BATCH_SIZE = 128

LEARNING_RATE = 0.001
REG_WEIGHT = 1e-4

MAX_EPOCHS = 100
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

# Separate output directory.
OUTPUT_DIR = Path(
    "experiments/results/lightgcn_grouped"
)

BEST_CHECKPOINT = OUTPUT_DIR / "best_model.pt"
LAST_CHECKPOINT = OUTPUT_DIR / "last_checkpoint.pt"

HISTORY_FILE = OUTPUT_DIR / "training_history.csv"
CONFIG_FILE = OUTPUT_DIR / "config.json"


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

    allocated = (
        torch.cuda.memory_allocated() / 1024**3
    )

    reserved = (
        torch.cuda.memory_reserved() / 1024**3
    )

    return {
        "allocated_gb": round(allocated, 3),
        "reserved_gb": round(reserved, 3)
    }


# ============================================================
# 3. Load and Validate Sparse Graph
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

    if scipy_adj.dtype != np.float32:

        scipy_adj = scipy_adj.astype(np.float32)

    # Validate graph symmetry.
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

    print("Graph dtype:", adjacency.dtype)

    return adjacency


# ============================================================
# 4. LightGCN Model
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

        # Layer 0: Initial embeddings.
        user_emb = self.user_embedding.weight

        item_emb = self.item_embedding.weight

        all_emb = torch.cat(
            [user_emb, item_emb],
            dim=0
        )

        embeddings = [all_emb]

        # Graph propagation.
        for layer in range(self.n_layers):

            all_emb = torch.sparse.mm(
                adjacency,
                all_emb
            )

            embeddings.append(all_emb)

        # Mean aggregation across layers 0, 1, 2, 3.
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

        # Propagated embeddings.
        batch_user_emb = user_emb[users]

        batch_pos_emb = item_emb[pos_items]

        batch_neg_emb = item_emb[neg_items]

        pos_scores = (
            batch_user_emb * batch_pos_emb
        ).sum(dim=1)

        neg_scores = (
            batch_user_emb * batch_neg_emb
        ).sum(dim=1)

        # Initial embeddings for L2 regularization.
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
# 5. Load Training and Validation Data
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

    if train.empty:
        raise ValueError("Training data is empty.")

    if validation.empty:
        raise ValueError("Validation data is empty.")

    if train.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError(
            "Duplicate training interactions detected."
        )

    if train["user_idx"].min() < 0:
        raise ValueError("Invalid user index.")

    if train["user_idx"].max() >= N_USERS:
        raise ValueError("User index out of bounds.")

    if train["item_idx"].min() < 0:
        raise ValueError("Invalid item index.")

    if train["item_idx"].max() >= N_ITEMS:
        raise ValueError("Item index out of bounds.")

    if validation["user_idx"].min() < 0:
        raise ValueError("Invalid validation user index.")

    if validation["user_idx"].max() >= N_USERS:
        raise ValueError("Validation user index out of bounds.")

    if validation["item_idx"].min() < 0:
        raise ValueError("Invalid validation item index.")

    if validation["item_idx"].max() >= N_ITEMS:
        raise ValueError("Validation item index out of bounds.")

    print("\n========== DATA SUMMARY ==========")

    print(f"Train interactions: {len(train):,}")

    print(f"Validation interactions: {len(validation):,}")

    print(f"Train users: {train['user_idx'].nunique():,}")

    print(f"Train items: {train['item_idx'].nunique():,}")

    return train, validation


# ============================================================
# 6. Build Training Interaction Matrix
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
            "Unexpected duplicate interactions."
        )

    return matrix


# ============================================================
# 7. Negative Sampling
# ============================================================

def sample_negative_items(
    users,
    positive_keys,
    rng
):

    """
    Uniformly sample items not observed by each user
    in the training set.

    Pair encoding:
        key = user_idx * N_ITEMS + item_idx

    Validation/Test labels are not used.
    """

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
    ego_neg_emb
):

    ranking_loss = -F.logsigmoid(
        pos_scores - neg_scores
    ).mean()

    # Regularize initial embeddings, not propagated embeddings.
    regularization = (
        ego_user_emb.pow(2).sum(dim=1) +
        ego_pos_emb.pow(2).sum(dim=1) +
        ego_neg_emb.pow(2).sum(dim=1)
    ).mean()

    return (
        ranking_loss +
        REG_WEIGHT * regularization
    )


# ============================================================
# 9. Full Ranking Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    adjacency,
    evaluation_df,
    train_matrix,
    device
):

    model.eval()

    # One full graph propagation for evaluation.
    user_emb, item_emb = model.compute_embeddings(
        adjacency
    )

    # Ground truth by user.
    ground_truth = {}

    for user, group in evaluation_df.groupby("user_idx"):

        ground_truth[int(user)] = set(
            group["item_idx"].astype(int).tolist()
        )

    eval_users = np.array(
        sorted(ground_truth.keys()),
        dtype=np.int64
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
                    if idcg > 0
                    else 0.0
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
# 10. Save Checkpoint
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

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "epoch": epoch,

        "best_epoch": best_epoch,

        "best_ndcg20": best_ndcg,

        "best_validation": best_validation,

        "config": config
    }

    torch.save(
        checkpoint,
        path
    )


# ============================================================
# 11. Grouped Gradient Accumulation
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

    """
    Train one group of mini-batches.

    Procedure:
        1. One full graph propagation.
        2. Detach propagated embeddings.
        3. Accumulate BPR gradients over the group.
        4. One backward pass through graph propagation.
        5. One Adam update.

    Each interaction contributes exactly once.
    """

    model.train()

    optimizer.zero_grad(set_to_none=True)

    # --------------------------------------------------------
    # Step 1: Graph Forward
    # --------------------------------------------------------

    graph_forward_start = time.time()

    propagated_user_emb, propagated_item_emb = (
        model.compute_embeddings(adjacency)
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    graph_forward_time = (
        time.time() - graph_forward_start
    )

    # --------------------------------------------------------
    # Step 2: Detached Embedding Gradient Accumulators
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

    # Determine exact number of samples in this group.
    group_start = start_batch * BATCH_SIZE

    group_end = min(
        end_batch * BATCH_SIZE,
        len(permutation)
    )

    group_size = group_end - group_start

    if group_size <= 0:
        raise ValueError("Empty training group.")

    # --------------------------------------------------------
    # Step 3: Batch-wise BPR Gradient Accumulation
    # --------------------------------------------------------

    batch_training_start = time.time()

    group_loss = 0.0

    actual_batches = end_batch - start_batch

    for batch_number, batch_idx in enumerate(
        range(start_batch, end_batch)
    ):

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

        # Weight each batch by its actual contribution
        # to the complete group's sample count.

        batch_weight = (
            len(indices) / group_size
        )

        weighted_loss = (
            batch_loss * batch_weight
        )

        # Only backward through the current batch graph.
        # The full LightGCN propagation graph is retained
        # for one final backward after the group.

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

    batch_training_time = (
        time.time() - batch_training_start
    )

    # --------------------------------------------------------
    # Step 4: One Graph Backward
    # --------------------------------------------------------

    graph_backward_start = time.time()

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

    graph_backward_time = (
        time.time() - graph_backward_start
    )

    # --------------------------------------------------------
    # Step 5: Adam Update
    # --------------------------------------------------------

    optimizer.step()

    # Release computation graph.
    del (
        propagated_user_emb,
        propagated_item_emb,
        user_emb,
        item_emb,
        permutation
    )

    return {

        "loss": float(group_loss),

        "graph_forward_time": graph_forward_time,

        "batch_training_time": batch_training_time,

        "graph_backward_time": graph_backward_time,

        "num_batches": actual_batches,

        "num_samples": group_size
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
    device
):

    epoch_start = time.time()

    # Shuffle interactions.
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

    total_forward_time = 0.0

    total_batch_time = 0.0

    total_backward_time = 0.0

    total_updates = 0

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

        group_stats = train_one_group(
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
            group_stats["loss"] *
            group_stats["num_samples"] /
            len(train_users)
        )

        total_forward_time += (
            group_stats["graph_forward_time"]
        )

        total_batch_time += (
            group_stats["batch_training_time"]
        )

        total_backward_time += (
            group_stats["graph_backward_time"]
        )

        total_updates += 1

        total_samples += group_stats["num_samples"]

        if (
            group_idx + 1
        ) % 20 == 0 or group_idx == num_groups - 1:

            print(
                f"\rGroups: {group_idx + 1}/{num_groups} | "
                f"Updates: {total_updates} | "
                f"Samples: {total_samples:,}",
                end="",
                flush=True
            )

    print()

    if total_samples != len(train_users):

        raise RuntimeError(
            "Training sample coverage mismatch."
        )

    epoch_time = time.time() - epoch_start

    return {

        "train_loss": float(total_loss),

        "graph_forward_time": total_forward_time,

        "batch_training_time": total_batch_time,

        "graph_backward_time": total_backward_time,

        "optimizer_updates": total_updates,

        "num_batches": num_batches,

        "training_samples": total_samples,

        "epoch_train_time": epoch_time
    }


# ============================================================
# 13. Main Training
# ============================================================

def train_model():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = get_device()

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train, validation = load_data()

    train_matrix = build_train_matrix(train)

    adjacency = load_graph(device)

    # --------------------------------------------------------
    # Prepare training arrays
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

    print(
        f"\nPositive pair keys prepared: "
        f"{len(positive_keys):,}"
    )

    rng = np.random.default_rng(SEED)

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
        min_lr=MIN_LR
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    num_batches = int(
        np.ceil(len(train_users) / BATCH_SIZE)
    )

    updates_per_epoch = int(
        np.ceil(num_batches / ACCUMULATION_STEPS)
    )

    config = {

        "model": "LightGCN",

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

        "regularization": REG_WEIGHT,

        "optimizer": "Adam",

        "loss": "BPR",

        "negative_sampling": (
            "Uniform over train-unobserved items"
        ),

        "training_strategy": (
            "Grouped gradient accumulation: "
            "one graph forward and backward "
            "per group of mini-batches"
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
        CONFIG_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== TRAINING CONFIGURATION ==========")

    print(json.dumps(
        config,
        indent=4,
        ensure_ascii=False
    ))

    # --------------------------------------------------------
    # Training state
    # --------------------------------------------------------

    history = []

    best_ndcg = -1.0

    best_epoch = 0

    best_validation = None

    patience_counter = 0

    # --------------------------------------------------------
    # Epoch loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        epoch_start = time.time()

        # ====================================================
        # Training
        # ====================================================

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

        # ====================================================
        # Validation
        # ====================================================

        validation_start = time.time()

        validation_metrics = evaluate(
            model,
            adjacency,
            validation,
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

        total_epoch_time = (
            time.time() - epoch_start
        )

        # ====================================================
        # Print results
        # ====================================================

        print("\n" + "=" * 65)

        print(f"Epoch {epoch}/{MAX_EPOCHS}")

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
            f"Batches per Epoch: "
            f"{train_stats['num_batches']}"
        )

        print(
            f"Gradient Accumulation Steps: "
            f"{ACCUMULATION_STEPS}"
        )

        print(
            f"Graph Forward Passes: "
            f"{train_stats['optimizer_updates']}"
        )

        print(
            f"Graph Backward Passes: "
            f"{train_stats['optimizer_updates']}"
        )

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
            f"Batch Training Time: "
            f"{train_stats['batch_training_time']:.2f}s"
        )

        print(
            f"Graph Backward Time: "
            f"{train_stats['graph_backward_time']:.2f}s"
        )

        print(
            f"Validation Time: "
            f"{validation_time:.2f}s"
        )

        print(
            f"Total Epoch Time: "
            f"{total_epoch_time:.2f}s"
        )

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

        # ====================================================
        # Save training history
        # ====================================================

        record = {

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

            "batch_training_time": (
                train_stats["batch_training_time"]
            ),

            "graph_backward_time": (
                train_stats["graph_backward_time"]
            ),

            "validation_time": validation_time,

            "epoch_time": total_epoch_time,

            **validation_metrics
        }

        history.append(record)

        # ====================================================
        # Save best checkpoint
        # ====================================================

        if current_ndcg > best_ndcg + MIN_DELTA:

            best_ndcg = current_ndcg

            best_epoch = epoch

            best_validation = validation_metrics

            patience_counter = 0

            save_checkpoint(
                BEST_CHECKPOINT,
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
                f"New best model saved. "
                f"Validation NDCG@20: {best_ndcg:.6f}"
            )

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # ====================================================
        # Save history
        # ====================================================

        pd.DataFrame(history).to_csv(
            HISTORY_FILE,
            index=False
        )

        # ====================================================
        # Save last checkpoint
        # ====================================================

        save_checkpoint(
            LAST_CHECKPOINT,
            model,
            optimizer,
            scheduler,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            config
        )

        # ====================================================
        # Early stopping
        # ====================================================

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n========== LIGHTGCN GROUPED TRAINING COMPLETED ==========")

    print(f"Last epoch: {epoch}")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Best Validation NDCG@20: "
        f"{best_ndcg:.6f}"
    )

    print(f"Best checkpoint: {BEST_CHECKPOINT}")

    print(f"Last checkpoint: {LAST_CHECKPOINT}")

    print(f"History: {HISTORY_FILE}")

    print("\nGrouped Gradient Accumulation completed.")

    print("Previous Full-Batch experiment was not modified.")


# ============================================================
# 14. Main
# ============================================================

if __name__ == "__main__":

    train_model()
