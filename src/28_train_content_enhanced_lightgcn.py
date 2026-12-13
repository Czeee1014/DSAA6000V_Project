#!/usr/bin/env python3
"""
28_train_content_enhanced_lightgcn.py

Content-Enhanced LightGCN for DSAA6000V.

Model:
    item_initial = item_cf + sigmoid(content_gate) * content_projection(content)
    user_initial = user_cf
    LightGCN propagates the combined user-item initial embeddings.
    Final user/item representations are the mean of layer 0..K embeddings.
    BPR loss trains the recommendation model end-to-end.

Protocol:
    Standard train.csv for graph construction and BPR training.
    Standard validation.csv for checkpoint selection and early stopping.
    Test data is deliberately not loaded by this training script.

Content-missing items:
    Their content vectors are zero and are explicitly masked after projection.
    They retain trainable collaborative item embeddings and remain in the graph
    and recommendation candidate catalog.

Outputs:
    experiments/results/content_enhanced_lightgcn/
        best_model.pt
        last_checkpoint.pt
        training_history.csv
        config.json
        summary.json
        validation_results.json
"""

import json
import random
import time
import hashlib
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
EMBEDDING_DIM = 64
N_LAYERS = 3

BATCH_SIZE = 4096
ACCUMULATION_STEPS = 4
EVAL_BATCH_SIZE = 128

LEARNING_RATE = 0.001
REG_WEIGHT = 1e-3

MAX_EPOCHS = 100
PATIENCE = 15
MIN_DELTA = 1e-4

SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
MIN_LR = 1e-5

TOP_K = [10, 20]

TRAIN_FILE = Path("data/splits/standard/train.csv")
VALIDATION_FILE = Path("data/splits/standard/validation.csv")
GRAPH_FILE = Path("data/graphs/standard/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

OUTPUT_DIR = Path("experiments/results/content_enhanced_lightgcn")


# ============================================================
# 2. Reproducibility and atomic persistence
# ============================================================
def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)
    
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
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


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# ============================================================
# 3. Data validation
# ============================================================

def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")

    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32},
    )

    if df.empty:
        raise ValueError(f"{name} data is empty.")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate user-item pairs in {name}.")

    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"{name}: user_idx out of range.")

    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item_idx out of range.")

    return df


def check_train_validation_disjoint(train, validation):
    train_keys = np.sort(
        train.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + train.item_idx.to_numpy(dtype=np.int64)
    )
    val_keys = (
        validation.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + validation.item_idx.to_numpy(dtype=np.int64)
    )

    pos = np.searchsorted(train_keys, val_keys)
    valid = pos < len(train_keys)
    overlap = np.zeros(len(val_keys), dtype=bool)
    overlap[valid] = train_keys[pos[valid]] == val_keys[valid]

    if overlap.any():
        raise ValueError(
            f"Train-validation leakage detected: {int(overlap.sum())} pairs."
        )


def build_train_matrix(train):
    matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (
                train.user_idx.to_numpy(),
                train.item_idx.to_numpy(),
            ),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    matrix.eliminate_zeros()

    if matrix.nnz != len(train):
        raise ValueError("Training matrix nnz does not match unique interactions.")

    return matrix


def prepare_ground_truth(validation):
    ground_truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in validation.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(ground_truth), dtype=np.int64)
    return ground_truth, users


# ============================================================
# 4. Load content vectors and graph
# ============================================================

def load_content_artifacts():
    for path in [
        CONTENT_EMBEDDINGS_FILE,
        CONTENT_FEATURES_FILE,
        CONTENT_CONFIG_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Content artifact missing: {path}")

    with open(CONTENT_CONFIG_FILE, "r", encoding="utf-8") as f:
        content_config = json.load(f)

    if int(content_config.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content embedding num_items mismatch.")

    if int(content_config.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content embedding dimension mismatch.")

    if content_config.get("row_alignment") != (
        "row index equals continuous item_idx"
    ):
        raise ValueError("Content embeddings are not confirmed item_idx-aligned.")

    embeddings = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )

    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)

    if embeddings.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(
            f"Content matrix shape {embeddings.shape}; "
            f"expected {(N_ITEMS, CONTENT_DIM)}."
        )

    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Content feature table has an invalid schema or row count.")

    indices = pd.to_numeric(features["item_idx"], errors="coerce").to_numpy()
    if not np.array_equal(indices, np.arange(N_ITEMS)):
        raise ValueError("Content features are not aligned by item_idx.")

    if "has_any_content" not in features.columns:
        raise ValueError("Content features lack has_any_content.")

    has_content = features["has_any_content"].astype(bool).to_numpy()
    nonzero_rows = np.linalg.norm(embeddings, axis=1) > 1e-12

    if not np.array_equal(has_content, nonzero_rows):
        raise ValueError("Content flags do not match zero/non-zero embedding rows.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Content embeddings contain NaN or Inf.")

    return embeddings, has_content, content_config


def load_normalized_graph(device):
    if not GRAPH_FILE.exists():
        raise FileNotFoundError(f"Standard graph not found: {GRAPH_FILE}")

    graph = sp.load_npz(GRAPH_FILE).tocoo().astype(np.float32)
    expected = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)

    if graph.shape != expected:
        raise ValueError(f"Graph shape {graph.shape}; expected {expected}.")

    if (graph - graph.T).nnz != 0:
        raise ValueError("Normalized adjacency is not symmetric.")

    indices = np.vstack([graph.row, graph.col]).astype(np.int64)
    values = graph.data.astype(np.float32, copy=False)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    print("Graph shape:", tuple(adjacency.shape))
    print("Graph NNZ:", f"{adjacency._nnz():,}")
    return adjacency


# ============================================================
# 5. Content-Enhanced LightGCN model
# ============================================================

class ContentEnhancedLightGCN(nn.Module):
    """
    User initial embedding:
        E_u^(0) = trainable user embedding

    Item initial embedding:
        E_i^(0) = trainable CF item embedding
                   + sigmoid(gate) * mask_i * W_c C_i

    mask_i is zero for games without content, so missing metadata cannot
    create a non-zero projection through a bias term.

    All initial embeddings are propagated through the Standard LightGCN graph.
    """

    def __init__(
        self,
        n_users,
        n_items,
        content_dim,
        embedding_dim,
        n_layers,
        content_embeddings,
        content_mask,
    ):
        super().__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        # Fixed pretrained semantic vectors; not fine-tuned.
        self.register_buffer(
            "content_embeddings",
            torch.as_tensor(content_embeddings, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "content_mask",
            torch.as_tensor(content_mask, dtype=torch.float32).view(-1, 1),
            persistent=True,
        )

        self.content_projection = nn.Linear(
            content_dim,
            embedding_dim,
            bias=False,
        )
        nn.init.xavier_uniform_(self.content_projection.weight)

        # sigmoid(-2.1972) ~= 0.10; bounded learnable content contribution.
        self.content_gate_logit = nn.Parameter(torch.tensor(-2.1972246))

    def content_gate(self):
        return torch.sigmoid(self.content_gate_logit)

    def initial_item_embeddings(self):
        projected = self.content_projection(self.content_embeddings)
        projected = projected * self.content_mask
        return self.item_embedding.weight + self.content_gate() * projected

    def compute_embeddings(self, adjacency):
        initial_items = self.initial_item_embeddings()
        all_embeddings = torch.cat(
            [self.user_embedding.weight, initial_items],
            dim=0,
        )

        layer_embeddings = [all_embeddings]

        for _ in range(self.n_layers):
            all_embeddings = torch.sparse.mm(adjacency, all_embeddings)
            layer_embeddings.append(all_embeddings)

        final_embeddings = torch.stack(
            layer_embeddings,
            dim=1,
        ).mean(dim=1)

        user_final = final_embeddings[:self.n_users]
        item_final = final_embeddings[self.n_users:]

        return user_final, item_final

    def score_batch(
        self,
        users,
        positive_items,
        negative_items,
        propagated_users,
        propagated_items,
    ):
        user_vectors = propagated_users[users]
        positive_vectors = propagated_items[positive_items]
        negative_vectors = propagated_items[negative_items]

        positive_scores = (user_vectors * positive_vectors).sum(dim=1)
        negative_scores = (user_vectors * negative_vectors).sum(dim=1)

        # Regularize the trainable ego embeddings and fused initial item vectors.
        ego_users = self.user_embedding(users)
        initial_items = self.initial_item_embeddings()
        ego_positive = initial_items[positive_items]
        ego_negative = initial_items[negative_items]

        return (
            positive_scores,
            negative_scores,
            ego_users,
            ego_positive,
            ego_negative,
        )


# ============================================================
# 6. Negative sampling and loss
# ============================================================

def sample_negative_items(users, positive_keys, rng):
    users = np.asarray(users, dtype=np.int64)

    negatives = rng.integers(
        0,
        N_ITEMS,
        size=len(users),
        dtype=np.int64,
    )

    def invalid_mask(candidates):
        keys = users * N_ITEMS + candidates
        positions = np.searchsorted(positive_keys, keys)

        invalid = np.zeros(len(keys), dtype=bool)
        valid = np.flatnonzero(positions < len(positive_keys))
        invalid[valid] = (
            positive_keys[positions[valid]] == keys[valid]
        )
        return invalid

    invalid = invalid_mask(negatives)

    while invalid.any():
        negatives[invalid] = rng.integers(
            0,
            N_ITEMS,
            size=int(invalid.sum()),
            dtype=np.int64,
        )
        invalid = invalid_mask(negatives)

    return negatives


def compute_bpr_loss(
    positive_scores,
    negative_scores,
    ego_users,
    ego_positive,
    ego_negative,
):
    ranking_loss = -F.logsigmoid(
        positive_scores - negative_scores
    ).mean()

    regularization = (
        ego_users.pow(2).sum(dim=1)
        + ego_positive.pow(2).sum(dim=1)
        + ego_negative.pow(2).sum(dim=1)
    ).mean()

    return ranking_loss + REG_WEIGHT * regularization


# ============================================================
# 7. Grouped gradient accumulation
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

    # One graph forward pass for this accumulation group.
    synchronize(device)
    forward_start = time.time()

    propagated_users_full, propagated_items_full = (
        model.compute_embeddings(adjacency)
    )

    synchronize(device)
    graph_forward_time = time.time() - forward_start

    # Keep graph propagation graph alive, but accumulate BPR gradients
    # on detached final embeddings to avoid retaining one graph per batch.
    propagated_users = (
        propagated_users_full.detach().requires_grad_(True)
    )
    propagated_items = (
        propagated_items_full.detach().requires_grad_(True)
    )

    group_start = start_batch * BATCH_SIZE
    group_end_index = min(end_batch * BATCH_SIZE, len(permutation))
    group_size = group_end_index - group_start

    if group_size <= 0:
        raise ValueError("Empty accumulation group.")

    batch_training_start = time.time()
    weighted_group_loss = 0.0
    samples_seen = 0

    for batch_idx in range(start_batch, end_batch):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(permutation))
        indices = permutation[start:end]

        batch_users = train_users[indices]
        batch_positive = train_items[indices]
        batch_negative = sample_negative_items(
            batch_users,
            positive_keys,
            negative_rng,
        )

        users_t = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )
        positive_t = torch.as_tensor(
            batch_positive, dtype=torch.long, device=device
        )
        negative_t = torch.as_tensor(
            batch_negative, dtype=torch.long, device=device
        )

        (
            positive_scores,
            negative_scores,
            ego_users,
            ego_positive,
            ego_negative,
        ) = model.score_batch(
            users_t,
            positive_t,
            negative_t,
            propagated_users,
            propagated_items,
        )

        loss = compute_bpr_loss(
            positive_scores,
            negative_scores,
            ego_users,
            ego_positive,
            ego_negative,
        )

        batch_size = len(indices)
        weighted_loss = loss * (batch_size / group_size)
        weighted_loss.backward()

        weighted_group_loss += loss.item() * batch_size / group_size
        samples_seen += batch_size

        del (
            users_t,
            positive_t,
            negative_t,
            positive_scores,
            negative_scores,
            ego_users,
            ego_positive,
            ego_negative,
            loss,
            weighted_loss,
        )

    synchronize(device)
    batch_training_time = time.time() - batch_training_start

    if samples_seen != group_size:
        raise RuntimeError(
            f"Accumulation group coverage mismatch: {samples_seen} != {group_size}"
        )

    if propagated_users.grad is None or propagated_items.grad is None:
        raise RuntimeError("No gradients accumulated for propagated embeddings.")

    # One backward pass through the graph propagation and content projection.
    synchronize(device)
    backward_start = time.time()

    torch.autograd.backward(
        tensors=[propagated_users_full, propagated_items_full],
        grad_tensors=[
            propagated_users.grad,
            propagated_items.grad,
        ],
    )

    synchronize(device)
    graph_backward_time = time.time() - backward_start

    optimizer.step()

    del (
        propagated_users_full,
        propagated_items_full,
        propagated_users,
        propagated_items,
    )

    return {
        "loss": float(weighted_group_loss),
        "samples": samples_seen,
        "graph_forward_time": graph_forward_time,
        "batch_training_time": batch_training_time,
        "graph_backward_time": graph_backward_time,
    }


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
    total_batch_time = 0.0
    total_backward = 0.0
    total_samples = 0

    for group_idx in range(num_groups):
        start_batch = group_idx * ACCUMULATION_STEPS
        end_batch = min(
            start_batch + ACCUMULATION_STEPS,
            num_batches,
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
            negative_rng=negative_rng,
            device=device,
        )

        total_loss += stats["loss"] * stats["samples"] / len(train_users)
        total_forward += stats["graph_forward_time"]
        total_batch_time += stats["batch_training_time"]
        total_backward += stats["graph_backward_time"]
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
            f"Epoch training coverage mismatch: "
            f"{total_samples} != {len(train_users)}"
        )

    return {
        "train_loss": float(total_loss),
        "num_batches": num_batches,
        "num_groups": num_groups,
        "optimizer_updates": num_groups,
        "training_samples": total_samples,
        "graph_forward_time": total_forward,
        "batch_training_time": total_batch_time,
        "graph_backward_time": total_backward,
        "training_time": time.time() - epoch_start,
    }


# ============================================================
# 8. Full-ranking validation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    adjacency,
    ground_truth,
    eval_users,
    train_matrix,
    device,
):
    model.eval()

    final_users, final_items = model.compute_embeddings(adjacency)

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    max_k = max(TOP_K)

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]

        users_t = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device,
        )

        scores = (final_users[users_t] @ final_items.T).clone()

        # Mask only Standard training interactions.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen_items = train_matrix.indices[lo:hi]
            if len(seen_items):
                scores[row, seen_items] = -torch.inf

        top_items = torch.topk(
            scores,
            k=max_k,
            dim=1,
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
                    1.0 / np.log2(rank + 2)
                    for rank in range(ideal_len)
                )

                ndcgs[k].append(
                    dcg / idcg if idcg > 0 else 0.0
                )

        processed = min(start + EVAL_BATCH_SIZE, len(eval_users))
        print(
            f"\rValidation users: {processed:,}/{len(eval_users):,}",
            end="",
            flush=True,
        )

    print()

    results = {"users_evaluated": int(len(eval_users))}
    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 9. Checkpoint and RNG state
# ============================================================

def capture_rng_state(negative_rng, permutation_rng):
    return {
        "negative_rng_state": negative_rng.bit_generator.state,
        "permutation_rng_state": permutation_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng_state(checkpoint, negative_rng, permutation_rng):
    negative_rng.bit_generator.state = checkpoint["negative_rng_state"]
    permutation_rng.bit_generator.state = checkpoint["permutation_rng_state"]

    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

    cuda_states = checkpoint.get("cuda_rng_state")
    if torch.cuda.is_available() and cuda_states is not None:
        torch.cuda.set_rng_state_all([
            state.detach().cpu().to(torch.uint8)
            for state in cuda_states
        ])


def make_checkpoint(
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
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_ndcg20": float(best_ndcg),
        "best_validation": best_validation,
        "patience_reference_ndcg20": float(patience_reference),
        "patience_counter": int(patience_counter),
        "config": config,
    }
    checkpoint.update(
        capture_rng_state(negative_rng, permutation_rng)
    )
    return checkpoint


# ============================================================
# 10. Main training
# ============================================================

def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    device = choose_device()

    print("\n========== CONTENT-ENHANCED LIGHTGCN ==========")
    print("Loading Standard training and validation data...")

    train = load_interactions(TRAIN_FILE, "Standard training")
    validation = load_interactions(VALIDATION_FILE, "Standard validation")
    check_train_validation_disjoint(train, validation)

    print("Training interactions:", f"{len(train):,}")
    print("Validation interactions:", f"{len(validation):,}")
    print("Training users/items:",
          f"{train.user_idx.nunique():,}/{train.item_idx.nunique():,}")

    print("\nLoading content embeddings...")
    content_embeddings, has_content, content_config = load_content_artifacts()

    print("Content embedding shape:", content_embeddings.shape)
    print("Content-eligible games:", f"{int(has_content.sum()):,}")
    print("Games without content:", f"{int((~has_content).sum()):,}")

    # Keep all item nodes in the collaborative graph, including content-missing games.
    train_matrix = build_train_matrix(train)
    ground_truth, eval_users = prepare_ground_truth(validation)

    print("\nLoading Standard normalized adjacency...")
    adjacency = load_normalized_graph(device)

    # Train pairs and sorted positive keys for split-specific negative sampling.
    train_users = train.user_idx.to_numpy(dtype=np.int64)
    train_items = train.item_idx.to_numpy(dtype=np.int64)
    positive_keys = np.sort(train_users * N_ITEMS + train_items)

    negative_rng = np.random.default_rng(SEED)
    permutation_rng = np.random.default_rng(SEED + 1)

    best_path = OUTPUT_DIR / "best_model.pt"
    last_path = OUTPUT_DIR / "last_checkpoint.pt"
    history_path = OUTPUT_DIR / "training_history.csv"
    config_path = OUTPUT_DIR / "config.json"
    summary_path = OUTPUT_DIR / "summary.json"
    validation_path = OUTPUT_DIR / "validation_results.json"

    num_batches = int(np.ceil(len(train) / BATCH_SIZE))
    updates_per_epoch = int(np.ceil(num_batches / ACCUMULATION_STEPS))

    config = {
        "model": "Content-Enhanced LightGCN",
        "version": "v1",
        "seed": SEED,
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_dimension": CONTENT_DIM,
        "embedding_dimension": EMBEDDING_DIM,
        "gcn_layers": N_LAYERS,
        "content_fusion": (
            "item_cf + sigmoid(content_gate_logit) * "
            "content_mask * Linear(content_embedding)"
        ),
        "initial_content_gate": 0.1,
        "learnable_content_gate": True,
        "missing_content_policy": (
            "Zero content contribution; retain trainable collaborative item embedding."
        ),
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "batches_per_epoch": num_batches,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "learning_rate": LEARNING_RATE,
        "regularization": REG_WEIGHT,
        "optimizer": "Adam",
        "loss": "BPR",
        "negative_sampling": "Uniform over Standard-train-unobserved items",
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "minimum_improvement": MIN_DELTA,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_patience": SCHEDULER_PATIENCE,
        "scheduler_factor": SCHEDULER_FACTOR,
        "min_learning_rate": MIN_LR,
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "graph_file": str(GRAPH_FILE),
        "content_embeddings_file": str(CONTENT_EMBEDDINGS_FILE),
        "content_features_file": str(CONTENT_FEATURES_FILE),
        "content_embedding_model": content_config.get("model_name"),
        "content_embedding_sha256": sha256_file(CONTENT_EMBEDDINGS_FILE),
        "train_interactions": len(train),
        "validation_interactions": len(validation),
        "content_eligible_items": int(has_content.sum()),
        "device": str(device),
        "evaluation": "Full ranking over all 10050 items",
        "top_k": TOP_K,
    }
    atomic_json_save(config, config_path)

    model = ContentEnhancedLightGCN(
        n_users=N_USERS,
        n_items=N_ITEMS,
        content_dim=CONTENT_DIM,
        embedding_dim=EMBEDDING_DIM,
        n_layers=N_LAYERS,
        content_embeddings=content_embeddings,
        content_mask=has_content.astype(np.float32),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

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
    start_epoch = 1
    best_epoch = 0
    best_ndcg = -1.0
    best_validation = None
    patience_reference = -1.0
    patience_counter = 0

    # --------------------------------------------------------
    # Resume only from this model's own output directory.
    # --------------------------------------------------------
    if last_path.exists():
        checkpoint = safe_torch_load(last_path, device)

        old_config = checkpoint.get("config", {})
        required_config = [
            "model",
            "version",
            "num_users",
            "num_items",
            "content_dimension",
            "embedding_dimension",
            "gcn_layers",
            "batch_size",
            "accumulation_steps",
            "regularization",
            "content_embedding_sha256",
        ]

        for key in required_config:
            if old_config.get(key) != config.get(key):
                raise ValueError(
                    f"Resume configuration mismatch for {key}: "
                    f"{old_config.get(key)} != {config.get(key)}"
                )

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_ndcg = float(checkpoint["best_ndcg20"])
        best_validation = checkpoint["best_validation"]
        patience_reference = float(
            checkpoint["patience_reference_ndcg20"]
        )
        patience_counter = int(checkpoint["patience_counter"])

        restore_rng_state(
            checkpoint,
            negative_rng,
            permutation_rng,
        )

        if history_path.exists():
            history_df = pd.read_csv(history_path)
            history = history_df.to_dict(orient="records")
            if int(history_df["epoch"].max()) != int(checkpoint["epoch"]):
                raise ValueError("History and latest checkpoint epochs mismatch.")

        print("\nResuming from checkpoint.")
        print("Last completed epoch:", start_epoch - 1)
        print("Next epoch:", start_epoch)
        print("Best epoch:", best_epoch)
        print("Best validation NDCG@20:", best_ndcg)
    else:
        print("\nStarting Content-Enhanced LightGCN from epoch 1.")

    print("\n========== TRAINING CONFIGURATION ==========")
    print(json.dumps(config, indent=4, ensure_ascii=False))
    print("Initial content gate:", f"{model.content_gate().item():.6f}")

    if start_epoch > MAX_EPOCHS:
        print("Training has already reached MAX_EPOCHS.")
        return

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------
    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_start = time.time()

        train_stats = train_one_epoch(
            model=model,
            adjacency=adjacency,
            optimizer=optimizer,
            train_users=train_users,
            train_items=train_items,
            positive_keys=positive_keys,
            negative_rng=negative_rng,
            permutation_rng=permutation_rng,
            device=device,
        )

        validation_start = time.time()
        validation_metrics = evaluate(
            model=model,
            adjacency=adjacency,
            ground_truth=ground_truth,
            eval_users=eval_users,
            train_matrix=train_matrix,
            device=device,
        )
        synchronize(device)
        validation_time = time.time() - validation_start

        current_ndcg = validation_metrics["NDCG@20"]

        scheduler.step(current_ndcg)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        # Actual raw best and early-stopping reference are independent.
        raw_improvement = current_ndcg > best_ndcg
        if raw_improvement:
            best_ndcg = current_ndcg
            best_epoch = epoch
            best_validation = validation_metrics

        significant_improvement = (
            current_ndcg > patience_reference + MIN_DELTA
        )

        if significant_improvement:
            patience_reference = current_ndcg
            patience_counter = 0
        else:
            patience_counter += 1

        content_gate_value = float(model.content_gate().detach().cpu().item())

        record = {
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
            "content_gate": content_gate_value,
            "patience_reference_ndcg20": patience_reference,
            "patience_counter": patience_counter,
            **validation_metrics,
        }
        history.append(record)

        print("\n" + "=" * 72)
        print(f"Content-Enhanced LightGCN | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {train_stats['train_loss']:.6f}")
        for key, value in validation_metrics.items():
            if key == "users_evaluated":
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")

        print(f"Content Gate: {content_gate_value:.6f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Optimizer Updates: {train_stats['optimizer_updates']}")
        print(f"Training Samples: {train_stats['training_samples']:,}")
        print(f"Graph Forward Time: {train_stats['graph_forward_time']:.2f}s")
        print(f"Graph Backward Time: {train_stats['graph_backward_time']:.2f}s")
        print(f"Batch Training Time: {train_stats['batch_training_time']:.2f}s")
        print(f"Validation Time: {validation_time:.2f}s")
        print(f"Total Epoch Time: {epoch_time:.2f}s")

        if device.type == "cuda":
            print(
                f"GPU Memory Allocated: "
                f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
            )
            print(
                f"GPU Memory Reserved: "
                f"{torch.cuda.memory_reserved() / 1024**3:.2f} GB"
            )

        if raw_improvement:
            print(f"New raw best NDCG@20: {best_ndcg:.6f}")

            best_checkpoint = make_checkpoint(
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
            atomic_torch_save(best_checkpoint, best_path)

        if significant_improvement:
            print("Significant validation improvement; patience reset.")
        else:
            print(f"No significant improvement: {patience_counter}/{PATIENCE}")

        atomic_csv_save(pd.DataFrame(history), history_path)

        last_checkpoint = make_checkpoint(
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
        atomic_torch_save(last_checkpoint, last_path)

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    summary = {
        "model": "Content-Enhanced LightGCN",
        "version": "v1",
        "train_interactions": int(len(train)),
        "validation_interactions": int(len(validation)),
        "content_eligible_items": int(has_content.sum()),
        "items_without_content": int((~has_content).sum()),
        "last_epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_ndcg20": float(best_ndcg),
        "best_validation": best_validation,
        "final_content_gate": float(model.content_gate().detach().cpu().item()),
        "final_patience_counter": int(patience_counter),
        "optimizer_updates_per_epoch": int(updates_per_epoch),
        "total_optimizer_updates": int(
            sum(int(row["optimizer_updates"]) for row in history)
        ),
        "total_training_time_seconds": float(time.time() - start_time),
        "early_stopping": bool(patience_counter >= PATIENCE),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": str(history_path),
    }

    atomic_json_save(summary, summary_path)
    atomic_json_save(best_validation, validation_path)

    print_section("CONTENT-ENHANCED LIGHTGCN TRAINING COMPLETED")
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print("Saved best model:", best_path)
    print("Saved validation results:", validation_path)


if __name__ == "__main__":
    main()
