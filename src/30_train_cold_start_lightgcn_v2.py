#!/usr/bin/env python3
"""
30_train_cold_start_lightgcn.py

Train a Content-Enhanced LightGCN under the strict item cold-start protocol.

Design:
- The graph is built only from warm_train interactions.
- Only warm items participate as positive and negative training samples.
- Cold validation/test items have no collaborative training edges.
- Warm items use trainable CF embeddings plus projected content embeddings.
- Cold items have their CF embedding masked to zero and are represented by
  projected content only. Since they are isolated in the warm graph, their
  final LightGCN representation is their layer-0 content representation
  divided by (n_layers + 1).
- Validation ranks only the cold-validation candidate catalog.
- Test interactions are not loaded or used for checkpoint selection.

Expected inputs (created by scripts 12/14/15):
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/cold_validation_interactions_content.csv
    data/splits/cold_start_rebalanced/warm_items.csv
    data/splits/cold_start_rebalanced/cold_validation_items.csv
    data/splits/cold_start_rebalanced/cold_test_items.csv
    data/splits/cold_start_rebalanced/cold_validation_candidates.csv
    data/graphs/cold_start/normalized_adjacency.npz
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    data/processed/content_embeddings/embedding_config.json

Outputs:
    experiments/results/cold_start_lightgcn/
        best_model.pt
        last_checkpoint.pt
        training_history.csv
        config.json
        summary.json
        validation_results.json
"""

import hashlib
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

SPLIT_DIR = Path("data/splits/cold_start_rebalanced")
TRAIN_FILE = SPLIT_DIR / "warm_train.csv"
VALIDATION_FILE = SPLIT_DIR / "cold_validation_interactions_content.csv"
WARM_ITEMS_FILE = SPLIT_DIR / "warm_items.csv"
COLD_VALIDATION_ITEMS_FILE = SPLIT_DIR / "cold_validation_items.csv"
COLD_TEST_ITEMS_FILE = SPLIT_DIR / "cold_test_items.csv"
VALIDATION_CANDIDATES_FILE = SPLIT_DIR / "cold_validation_candidates.csv"
TEST_CANDIDATES_FILE = SPLIT_DIR / "cold_test_candidates.csv"

GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

OUTPUT_DIR = Path("experiments/results/cold_start_lightgcn")


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
    if torch.cuda.is_available():
        print("CUDA available:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("CUDA unavailable. Using CPU.")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def atomic_torch_save(obj, path):
    path = Path(path)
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


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def find_item_index_column(df, required=True):
    candidates = [
        "item_idx", "item_index", "item_id_idx",
        "game_idx", "game_index",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise ValueError(
            "Could not find item index column. "
            f"Available columns: {list(df.columns)}"
        )
    return None


# ============================================================
# 3. Load data and enforce strict item separation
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
        raise ValueError(f"{name} is empty.")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate user-item pairs in {name}.")

    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"{name}: user_idx out of range.")

    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item_idx out of range.")

    return df


def load_item_set(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} file not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    col = find_item_index_column(df, required=True)
    values = pd.to_numeric(df[col], errors="coerce")

    if values.isna().any():
        raise ValueError(f"{name} contains missing/non-numeric item indices.")

    items = values.astype(np.int64).to_numpy()

    if len(items) == 0:
        raise ValueError(f"{name} is empty.")
    if items.min() < 0 or items.max() >= N_ITEMS:
        raise ValueError(f"{name}: item index out of range.")
    if len(np.unique(items)) != len(items):
        raise ValueError(f"{name} contains duplicate item indices.")

    return np.sort(items)


def validate_protocol(train, validation, warm_items, cold_val_items, cold_test_items):
    train_items = np.sort(train.item_idx.unique().astype(np.int64))

    if not np.isin(train_items, warm_items).all():
        raise ValueError("Training interactions contain items outside warm_items.")

    if np.intersect1d(warm_items, cold_val_items).size:
        raise ValueError("Warm and cold-validation item sets overlap.")

    if np.intersect1d(warm_items, cold_test_items).size:
        raise ValueError("Warm and cold-test item sets overlap.")

    if np.intersect1d(cold_val_items, cold_test_items).size:
        raise ValueError("Cold-validation and cold-test item sets overlap.")

    val_items = np.sort(validation.item_idx.unique().astype(np.int64))
    if not np.isin(val_items, cold_val_items).all():
        raise ValueError(
            "Cold validation interactions contain items outside "
            "cold_validation_items."
        )

    # The content-only validation file should contain only content-eligible items.
    return {
        "warm_items": int(len(warm_items)),
        "cold_validation_items": int(len(cold_val_items)),
        "cold_test_items": int(len(cold_test_items)),
        "warm_train_items_observed": int(len(train_items)),
        "validation_items_observed": int(len(val_items)),
        "warm_validation_overlap": int(
            np.intersect1d(warm_items, val_items).size
        ),
        "validation_test_item_overlap": int(
            np.intersect1d(cold_val_items, cold_test_items).size
        ),
    }


def check_validation_users_have_warm_history(train, validation):
    warm_users = np.unique(train.user_idx.to_numpy(dtype=np.int64))
    validation_users = np.unique(validation.user_idx.to_numpy(dtype=np.int64))
    missing = np.setdiff1d(validation_users, warm_users)

    if len(missing):
        raise ValueError(
            f"{len(missing)} cold-validation users have no warm training history. "
            f"Examples: {missing[:10].tolist()}"
        )

    return len(validation_users)


def prepare_ground_truth(validation):
    truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in validation.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(truth), dtype=np.int64)
    return truth, users


# ============================================================
# 4. Content and graph loading
# ============================================================

def load_content_artifacts():
    for path in [
        CONTENT_EMBEDDINGS_FILE,
        CONTENT_FEATURES_FILE,
        CONTENT_CONFIG_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing content artifact: {path}")

    with open(CONTENT_CONFIG_FILE, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    if int(cfg.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content embedding num_items mismatch.")
    if int(cfg.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content embedding dimension mismatch.")
    if cfg.get("row_alignment") != "row index equals continuous item_idx":
        raise ValueError("Content embeddings are not confirmed item_idx-aligned.")

    embeddings = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )
    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)

    if embeddings.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content embedding shape: {embeddings.shape}")
    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Invalid content feature table.")

    indices = pd.to_numeric(features.item_idx, errors="coerce").to_numpy()
    if not np.array_equal(indices, np.arange(N_ITEMS)):
        raise ValueError("Content features are not aligned by item_idx.")

    if "has_any_content" not in features.columns:
        raise ValueError("Content features lack has_any_content.")

    has_content = features.has_any_content.astype(bool).to_numpy()
    nonzero = np.linalg.norm(embeddings, axis=1) > 1e-12

    if not np.array_equal(has_content, nonzero):
        raise ValueError("Content flags disagree with embedding zero rows.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Content embeddings contain NaN or Inf.")

    return embeddings, has_content, cfg


def load_graph(device):
    if not GRAPH_FILE.exists():
        raise FileNotFoundError(f"Cold-start graph not found: {GRAPH_FILE}")

    graph = sp.load_npz(GRAPH_FILE).tocoo().astype(np.float32)
    expected_shape = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)

    if graph.shape != expected_shape:
        raise ValueError(
            f"Cold-start graph shape {graph.shape}; expected {expected_shape}."
        )
    if (graph - graph.T).nnz != 0:
        raise ValueError("Cold-start normalized adjacency is not symmetric.")

    indices = np.vstack([graph.row, graph.col]).astype(np.int64)
    values = graph.data.astype(np.float32, copy=False)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected_shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    print("Graph shape:", tuple(adjacency.shape))
    print("Graph NNZ:", f"{adjacency._nnz():,}")
    return adjacency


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
        raise ValueError("Warm training matrix nnz mismatch.")
    return matrix


def load_candidate_items(path, name, fallback_interactions=None):
    if path.exists():
        candidate_df = pd.read_csv(path, low_memory=False)
        col = find_item_index_column(candidate_df, required=True)
        values = pd.to_numeric(candidate_df[col], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{name} has invalid item indices.")
        candidates = np.sort(values.astype(np.int64).unique())
    elif fallback_interactions is not None:
        print(
            f"WARNING: {name} file not found; deriving candidates from "
            "the content-filtered interaction file."
        )
        candidates = np.sort(
            fallback_interactions.item_idx.unique().astype(np.int64)
        )
    else:
        raise FileNotFoundError(f"{name} file not found: {path}")

    if len(candidates) < max(TOP_K):
        raise ValueError(f"{name} contains fewer candidates than max K.")
    if candidates.min() < 0 or candidates.max() >= N_ITEMS:
        raise ValueError(f"{name} item index out of range.")

    return candidates


# ============================================================
# 5. Model
# ============================================================

class ColdStartContentLightGCN(nn.Module):
    """
    Warm item:
        trainable CF embedding + gated projected content embedding

    Cold item:
        zero CF embedding + gated projected content embedding

    Cold items have no graph edges in the warm graph. Their final LightGCN
    representation therefore retains their layer-0 content representation
    (scaled by 1 / (n_layers + 1) under mean layer aggregation).
    """

    def __init__(
        self,
        n_users,
        n_items,
        content_dim,
        embedding_dim,
        n_layers,
        content_embeddings,
        has_content,
        warm_item_mask,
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

        self.register_buffer(
            "content_embeddings",
            torch.as_tensor(content_embeddings, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "content_mask",
            torch.as_tensor(has_content, dtype=torch.float32).view(-1, 1),
            persistent=True,
        )
        self.register_buffer(
            "warm_item_mask",
            torch.as_tensor(warm_item_mask, dtype=torch.float32).view(-1, 1),
            persistent=True,
        )

        self.content_projection = nn.Linear(
            content_dim,
            embedding_dim,
            bias=False,
        )
        nn.init.xavier_uniform_(self.content_projection.weight)

        self.content_gate_logit = nn.Parameter(torch.tensor(-2.1972246))

    def content_gate(self):
        return torch.sigmoid(self.content_gate_logit)

    def initial_item_embeddings(self):
        projected = self.content_projection(self.content_embeddings)
        projected = projected * self.content_mask

        collaborative = self.item_embedding.weight * self.warm_item_mask

        return collaborative + self.content_gate() * projected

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

        final = torch.stack(layer_embeddings, dim=1).mean(dim=1)

        return final[:self.n_users], final[self.n_users:]


# ============================================================
# 6. Warm-only negative sampling and BPR loss
# ============================================================

def sample_negative_items(users, warm_item_ids, positive_keys, rng):
    """
    Sample negatives only from warm items.

    Cold items are never sampled as training negatives: doing so would
    incorrectly teach the model that unseen cold items are dislikes.
    """
    users = np.asarray(users, dtype=np.int64)
    warm_item_ids = np.asarray(warm_item_ids, dtype=np.int64)

    negatives = warm_item_ids[
        rng.integers(0, len(warm_item_ids), size=len(users))
    ]

    def invalid_mask(candidates):
        keys = users * N_ITEMS + candidates
        positions = np.searchsorted(positive_keys, keys)

        invalid = np.zeros(len(keys), dtype=bool)
        valid = np.flatnonzero(positions < len(positive_keys))
        invalid[valid] = positive_keys[positions[valid]] == keys[valid]
        return invalid

    invalid = invalid_mask(negatives)

    while invalid.any():
        negatives[invalid] = warm_item_ids[
            rng.integers(0, len(warm_item_ids), size=int(invalid.sum()))
        ]
        invalid = invalid_mask(negatives)

    return negatives


def compute_bpr_loss(pos_scores, neg_scores, ego_users, ego_pos, ego_neg):
    ranking = -F.logsigmoid(pos_scores - neg_scores).mean()
    regularization = (
        ego_users.pow(2).sum(dim=1)
        + ego_pos.pow(2).sum(dim=1)
        + ego_neg.pow(2).sum(dim=1)
    ).mean()
    return ranking + REG_WEIGHT * regularization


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
    warm_item_ids,
    negative_rng,
    device,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)

    synchronize(device)
    t0 = time.time()
    propagated_users_full, propagated_items_full = model.compute_embeddings(adjacency)
    synchronize(device)
    forward_time = time.time() - t0

    propagated_users = propagated_users_full.detach().requires_grad_(True)
    propagated_items = propagated_items_full.detach().requires_grad_(True)

    group_start = start_batch * BATCH_SIZE
    group_end = min(end_batch * BATCH_SIZE, len(permutation))
    group_size = group_end - group_start

    total_loss = 0.0
    seen = 0
    batch_t0 = time.time()

    for batch_idx in range(start_batch, end_batch):
        start = batch_idx * BATCH_SIZE
        end = min(start + BATCH_SIZE, len(permutation))
        indices = permutation[start:end]

        users_np = train_users[indices]
        pos_np = train_items[indices]
        neg_np = sample_negative_items(
            users_np,
            warm_item_ids,
            positive_keys,
            negative_rng,
        )

        users_t = torch.as_tensor(users_np, dtype=torch.long, device=device)
        pos_t = torch.as_tensor(pos_np, dtype=torch.long, device=device)
        neg_t = torch.as_tensor(neg_np, dtype=torch.long, device=device)

        u = propagated_users[users_t]
        p = propagated_items[pos_t]
        n = propagated_items[neg_t]

        pos_scores = (u * p).sum(dim=1)
        neg_scores = (u * n).sum(dim=1)

        # Regularize trainable user embeddings and warm fused item embeddings.
        ego_u = model.user_embedding(users_t)
        initial_items = model.initial_item_embeddings()
        ego_p = initial_items[pos_t]
        ego_n = initial_items[neg_t]

        loss = compute_bpr_loss(
            pos_scores, neg_scores, ego_u, ego_p, ego_n
        )

        batch_size = len(indices)
        weighted_loss = loss * (batch_size / group_size)
        weighted_loss.backward()

        total_loss += loss.item() * batch_size / group_size
        seen += batch_size

        del users_t, pos_t, neg_t, u, p, n
        del pos_scores, neg_scores, ego_u, ego_p, ego_n, loss, weighted_loss
        del initial_items

    synchronize(device)
    batch_time = time.time() - batch_t0

    if seen != group_size:
        raise RuntimeError(f"Group sample mismatch: {seen} != {group_size}")

    if propagated_users.grad is None or propagated_items.grad is None:
        raise RuntimeError("Missing propagated embedding gradients.")

    synchronize(device)
    t1 = time.time()
    torch.autograd.backward(
        [propagated_users_full, propagated_items_full],
        [propagated_users.grad, propagated_items.grad],
    )
    synchronize(device)
    backward_time = time.time() - t1

    optimizer.step()

    del propagated_users_full, propagated_items_full
    del propagated_users, propagated_items

    return {
        "loss": float(total_loss),
        "samples": seen,
        "forward_time": forward_time,
        "batch_time": batch_time,
        "backward_time": backward_time,
    }


def train_one_epoch(
    model,
    adjacency,
    optimizer,
    train_users,
    train_items,
    positive_keys,
    warm_item_ids,
    negative_rng,
    permutation_rng,
    device,
):
    t0 = time.time()
    permutation = permutation_rng.permutation(len(train_users))

    num_batches = int(np.ceil(len(permutation) / BATCH_SIZE))
    num_groups = int(np.ceil(num_batches / ACCUMULATION_STEPS))

    loss_sum = 0.0
    forward_sum = 0.0
    batch_sum = 0.0
    backward_sum = 0.0
    samples_sum = 0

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
            warm_item_ids=warm_item_ids,
            negative_rng=negative_rng,
            device=device,
        )

        loss_sum += stats["loss"] * stats["samples"] / len(train_users)
        forward_sum += stats["forward_time"]
        batch_sum += stats["batch_time"]
        backward_sum += stats["backward_time"]
        samples_sum += stats["samples"]

        if (group_idx + 1) % 20 == 0 or group_idx == num_groups - 1:
            print(
                f"\rGroups: {group_idx + 1}/{num_groups} | "
                f"Updates: {group_idx + 1} | Samples: {samples_sum:,}",
                end="",
                flush=True,
            )

    print()

    if samples_sum != len(train_users):
        raise RuntimeError(
            f"Epoch coverage mismatch: {samples_sum} != {len(train_users)}"
        )

    return {
        "train_loss": float(loss_sum),
        "num_batches": num_batches,
        "num_groups": num_groups,
        "optimizer_updates": num_groups,
        "training_samples": samples_sum,
        "graph_forward_time": forward_sum,
        "batch_training_time": batch_sum,
        "graph_backward_time": backward_sum,
        "training_time": time.time() - t0,
    }


# ============================================================
# 8. Cold-candidate full-ranking validation
# ============================================================

@torch.no_grad()
def evaluate_cold_validation(
    model,
    adjacency,
    ground_truth,
    eval_users,
    candidate_items,
    device,
):
    model.eval()
    final_users, final_items = model.compute_embeddings(adjacency)

    candidate_t = torch.as_tensor(
        candidate_items,
        dtype=torch.long,
        device=device,
    )
    candidate_embeddings = final_items[candidate_t]

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    candidate_set = set(candidate_items.tolist())

    if len(candidate_items) < max(TOP_K):
        raise ValueError("Cold validation candidate count is smaller than max K.")

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device,
        )

        scores = final_users[users_t] @ candidate_embeddings.T
        top_positions = torch.topk(
            scores,
            k=max(TOP_K),
            dim=1,
        ).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            targets = ground_truth[int(user)]
            ranked_items = candidate_items[top_positions[row]].tolist()

            # Every validation target must be inside the candidate catalog.
            missing_targets = targets.difference(candidate_set)
            if missing_targets:
                raise ValueError(
                    f"Validation user {user} has targets outside candidate catalog: "
                    f"{list(missing_targets)[:10]}"
                )

            for k in TOP_K:
                hits = [
                    1 if item in targets else 0
                    for item in ranked_items[:k]
                ]
                recalls[k].append(sum(hits) / len(targets))

                dcg = sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                )
                ideal_len = min(len(targets), k)
                idcg = sum(
                    1.0 / np.log2(rank + 2)
                    for rank in range(ideal_len)
                )
                ndcgs[k].append(dcg / idcg if idcg else 0.0)

        done = min(start + EVAL_BATCH_SIZE, len(eval_users))
        print(
            f"\rCold validation users: {done:,}/{len(eval_users):,}",
            end="",
            flush=True,
        )

    print()

    results = {
        "protocol": "Strict Item Cold-Start",
        "candidate_policy": "Rank only cold-validation content-eligible items",
        "users_evaluated": int(len(eval_users)),
        "validation_interactions": int(
            sum(len(ground_truth[int(u)]) for u in eval_users)
        ),
        "cold_validation_candidates": int(len(candidate_items)),
        "graph_node_universe_items": int(N_ITEMS),
        "evaluation": "Full ranking over cold-validation candidate catalog",
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 9. Checkpoint helpers
# ============================================================

def capture_rng(negative_rng, permutation_rng):
    return {
        "negative_rng_state": negative_rng.bit_generator.state,
        "permutation_rng_state": permutation_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (
            [x.cpu() for x in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else None
        ),
    }


def restore_rng(checkpoint, negative_rng, permutation_rng):
    negative_rng.bit_generator.state = checkpoint["negative_rng_state"]
    permutation_rng.bit_generator.state = checkpoint["permutation_rng_state"]

    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())

    states = checkpoint.get("cuda_rng_state")
    if torch.cuda.is_available() and states is not None:
        torch.cuda.set_rng_state_all([
            x.detach().cpu().to(torch.uint8) for x in states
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
    result = {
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
    result.update(capture_rng(negative_rng, permutation_rng))
    return result


# ============================================================
# 10. Main
# ============================================================

def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    device = choose_device()

    print_section("LOADING STRICT COLD-START DATA")

    train = load_interactions(TRAIN_FILE, "Warm training")
    validation = load_interactions(VALIDATION_FILE, "Cold validation content")

    warm_items = load_item_set(WARM_ITEMS_FILE, "Warm items")
    cold_val_items = load_item_set(
        COLD_VALIDATION_ITEMS_FILE, "Cold validation items"
    )
    cold_test_items = load_item_set(
        COLD_TEST_ITEMS_FILE, "Cold test items"
    )

    protocol_stats = validate_protocol(
        train, validation, warm_items, cold_val_items, cold_test_items
    )
    validation_users_count = check_validation_users_have_warm_history(
        train, validation
    )

    ground_truth, eval_users = prepare_ground_truth(validation)
    candidate_items = load_candidate_items(
        VALIDATION_CANDIDATES_FILE,
        "Cold validation candidates",
        fallback_interactions=validation,
    )
    test_candidate_items = load_candidate_items(
        TEST_CANDIDATES_FILE,
        "Cold test candidates",
        fallback_interactions=None,
    )

    # All validation targets must be in the declared cold-validation candidate set.
    observed_val_items = np.sort(validation.item_idx.unique().astype(np.int64))
    if not np.isin(observed_val_items, candidate_items).all():
        raise ValueError("Some validation targets are missing from candidate catalog.")

    print("Warm training interactions:", f"{len(train):,}")
    print("Warm items:", f"{len(warm_items):,}")
    print("Cold validation items:", f"{len(cold_val_items):,}")
    print("Cold test items:", f"{len(cold_test_items):,}")
    print("Validation content interactions:", f"{len(validation):,}")
    print("Validation users:", f"{validation_users_count:,}")
    print("Validation candidates:", f"{len(candidate_items):,}")
    print("Test candidates (metadata audit only):", f"{len(test_candidate_items):,}")
    print("Protocol checks:", json.dumps(protocol_stats, indent=4))

    # Content features for warm and cold items are both available at training time.
    content_embeddings, has_content, content_cfg = load_content_artifacts()

    # The item partitions contain all 1,005 cold items, including some
    # without metadata. The candidate catalogs and content-filtered
    # interaction files must contain only content-eligible items.
    if not has_content[candidate_items].all():
        raise ValueError(
            "Cold validation candidate catalog contains items without content."
        )
    if not has_content[test_candidate_items].all():
        raise ValueError(
            "Cold test candidate catalog contains items without content."
        )

    # Content-filtered validation interactions must target content-eligible items.
    if not has_content[validation.item_idx.to_numpy(dtype=np.int64)].all():
        raise ValueError(
            "Cold validation content interactions contain items without content."
        )

    # Warm graph includes warm_train interactions only.
    adjacency = load_graph(device)
    train_matrix = build_train_matrix(train)

    train_users = train.user_idx.to_numpy(dtype=np.int64)
    train_items = train.item_idx.to_numpy(dtype=np.int64)

    # Assert all positive items are warm and no cold items enter training.
    if not np.isin(train_items, warm_items).all():
        raise ValueError("Cold item leakage into warm training samples.")

    warm_item_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_item_mask[warm_items] = 1.0

    # For the graph, cold item nodes must be isolated.
    graph_csr = sp.load_npz(GRAPH_FILE).tocsr()
    item_degrees = np.asarray(
        graph_csr[N_USERS:, :].sum(axis=1)
    ).reshape(-1)

    # Degree of normalized adjacency is not the raw degree, but isolated
    # nodes must still have exactly zero rows.
    graph_row_nnz = np.diff(graph_csr.indptr)
    cold_item_row_nnz = graph_row_nnz[N_USERS + cold_val_items]
    cold_test_row_nnz = graph_row_nnz[N_USERS + cold_test_items]

    if np.any(cold_item_row_nnz != 0) or np.any(cold_test_row_nnz != 0):
        raise ValueError(
            "Cold validation/test items have graph edges. "
            "Strict item cold-start protocol is violated."
        )

    positive_keys = np.sort(train_users * N_ITEMS + train_items)

    negative_rng = np.random.default_rng(SEED)
    permutation_rng = np.random.default_rng(SEED + 1)

    num_batches = int(np.ceil(len(train) / BATCH_SIZE))
    updates_per_epoch = int(np.ceil(num_batches / ACCUMULATION_STEPS))

    config = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "version": "v1",
        "seed": SEED,
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_dimension": CONTENT_DIM,
        "embedding_dimension": EMBEDDING_DIM,
        "gcn_layers": N_LAYERS,
        "content_fusion": (
            "warm_item_cf + sigmoid(gate) * projected_content; "
            "cold_item_cf_masked_to_zero + sigmoid(gate) * projected_content"
        ),
        "initial_content_gate": 0.1,
        "cold_item_collaborative_embedding": "masked to zero",
        "negative_sampling": "Uniform over warm items unobserved by each user",
        "cold_items_excluded_from_training_negatives": True,
        "graph_file": str(GRAPH_FILE),
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "warm_items_file": str(WARM_ITEMS_FILE),
        "cold_validation_items_file": str(COLD_VALIDATION_ITEMS_FILE),
        "cold_test_items_file": str(COLD_TEST_ITEMS_FILE),
        "validation_candidates_file": str(VALIDATION_CANDIDATES_FILE),
        "content_embeddings_file": str(CONTENT_EMBEDDINGS_FILE),
        "content_embedding_model": content_cfg.get("model_name"),
        "content_embedding_sha256": sha256_file(CONTENT_EMBEDDINGS_FILE),
        "train_interactions": int(len(train)),
        "validation_interactions": int(len(validation)),
        "warm_item_count": int(len(warm_items)),
        "cold_validation_item_count": int(len(cold_val_items)),
        "cold_test_item_count": int(len(cold_test_items)),
        "validation_candidate_count": int(len(candidate_items)),
        "test_candidate_count": int(len(test_candidate_items)),
        "test_candidates_file": str(TEST_CANDIDATES_FILE),
        "batch_size": BATCH_SIZE,
        "accumulation_steps": ACCUMULATION_STEPS,
        "optimizer_updates_per_epoch": updates_per_epoch,
        "learning_rate": LEARNING_RATE,
        "regularization": REG_WEIGHT,
        "optimizer": "Adam",
        "loss": "BPR",
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "scheduler": "ReduceLROnPlateau",
        "scheduler_patience": SCHEDULER_PATIENCE,
        "scheduler_factor": SCHEDULER_FACTOR,
        "min_learning_rate": MIN_LR,
        "evaluation": "Full ranking over cold-validation content candidates",
        "top_k": TOP_K,
        "device": str(device),
        "protocol_checks": protocol_stats,
    }

    config_path = OUTPUT_DIR / "config.json"
    best_path = OUTPUT_DIR / "best_model.pt"
    last_path = OUTPUT_DIR / "last_checkpoint.pt"
    history_path = OUTPUT_DIR / "training_history.csv"
    summary_path = OUTPUT_DIR / "summary.json"
    validation_results_path = OUTPUT_DIR / "validation_results.json"

    atomic_json_save(config, config_path)

    model = ColdStartContentLightGCN(
        N_USERS,
        N_ITEMS,
        CONTENT_DIM,
        EMBEDDING_DIM,
        N_LAYERS,
        content_embeddings,
        has_content.astype(np.float32),
        warm_item_mask,
    ).to(device)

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
    best_epoch = 0
    best_ndcg = -1.0
    best_validation = None
    patience_reference = -1.0
    patience_counter = 0
    start_epoch = 1

    # Resume only from this experiment's own checkpoint.
    if last_path.exists():
        checkpoint = safe_torch_load(last_path, device)
        old_cfg = checkpoint.get("config", {})

        for key in [
            "model", "version", "num_users", "num_items",
            "content_dimension", "embedding_dimension", "gcn_layers",
            "batch_size", "accumulation_steps", "content_embedding_sha256",
            "warm_items_file", "validation_file",
        ]:
            if old_cfg.get(key) != config.get(key):
                raise ValueError(
                    f"Resume config mismatch for {key}: "
                    f"{old_cfg.get(key)!r} != {config.get(key)!r}"
                )

        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = int(checkpoint["epoch"]) + 1
        best_epoch = int(checkpoint["best_epoch"])
        best_ndcg = float(checkpoint["best_ndcg20"])
        best_validation = checkpoint["best_validation"]
        patience_reference = float(checkpoint["patience_reference_ndcg20"])
        patience_counter = int(checkpoint["patience_counter"])

        restore_rng(checkpoint, negative_rng, permutation_rng)

        if history_path.exists():
            history_df = pd.read_csv(history_path)
            history = history_df.to_dict(orient="records")
            if int(history_df.epoch.max()) != int(checkpoint["epoch"]):
                raise ValueError("History and checkpoint epoch mismatch.")

        print("Resuming from epoch:", start_epoch)
    else:
        print("Starting cold-start training from epoch 1.")

    print_section("TRAINING CONFIGURATION")
    print(json.dumps(config, indent=4, ensure_ascii=False))
    print("Initial content gate:", f"{model.content_gate().item():.6f}")

    if start_epoch > MAX_EPOCHS:
        print("Training already reached MAX_EPOCHS.")
        return

    for epoch in range(start_epoch, MAX_EPOCHS + 1):
        epoch_start = time.time()

        train_stats = train_one_epoch(
            model,
            adjacency,
            optimizer,
            train_users,
            train_items,
            positive_keys,
            warm_items,
            negative_rng,
            permutation_rng,
            device,
        )

        val_start = time.time()
        val_metrics = evaluate_cold_validation(
            model,
            adjacency,
            ground_truth,
            eval_users,
            candidate_items,
            device,
        )
        synchronize(device)
        validation_time = time.time() - val_start

        current_ndcg = val_metrics["NDCG@20"]
        scheduler.step(current_ndcg)
        current_lr = optimizer.param_groups[0]["lr"]
        epoch_time = time.time() - epoch_start

        raw_improvement = current_ndcg > best_ndcg
        if raw_improvement:
            best_ndcg = current_ndcg
            best_epoch = epoch
            best_validation = val_metrics

        significant_improvement = (
            current_ndcg > patience_reference + MIN_DELTA
        )
        if significant_improvement:
            patience_reference = current_ndcg
            patience_counter = 0
        else:
            patience_counter += 1

        gate_value = float(model.content_gate().detach().cpu().item())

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
            "content_gate": gate_value,
            "patience_reference_ndcg20": patience_reference,
            "patience_counter": patience_counter,
            **val_metrics,
        }
        history.append(record)

        print("\n" + "=" * 72)
        print(f"Cold-Start Content-Enhanced LightGCN | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {train_stats['train_loss']:.6f}")
        for key, value in val_metrics.items():
            if isinstance(value, (int, np.integer)):
                print(f"{key}: {value:,}")
            elif isinstance(value, (float, np.floating)):
                print(f"{key}: {value:.6f}")
            else:
                print(f"{key}: {value}")
        print(f"Content Gate: {gate_value:.6f}")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Optimizer Updates: {train_stats['optimizer_updates']}")
        print(f"Training Samples: {train_stats['training_samples']:,}")
        print(f"Graph Forward Time: {train_stats['graph_forward_time']:.2f}s")
        print(f"Graph Backward Time: {train_stats['graph_backward_time']:.2f}s")
        print(f"Batch Training Time: {train_stats['batch_training_time']:.2f}s")
        print(f"Validation Time: {validation_time:.2f}s")
        print(f"Total Epoch Time: {epoch_time:.2f}s")

        if device.type == "cuda":
            print(f"GPU Memory Allocated: {torch.cuda.memory_allocated()/1024**3:.2f} GB")
            print(f"GPU Memory Reserved: {torch.cuda.memory_reserved()/1024**3:.2f} GB")

        if raw_improvement:
            print(f"New raw best NDCG@20: {best_ndcg:.6f}")
            best_checkpoint = make_checkpoint(
                model, optimizer, scheduler, epoch, best_epoch, best_ndcg,
                best_validation, patience_reference, patience_counter,
                config, negative_rng, permutation_rng,
            )
            atomic_torch_save(best_checkpoint, best_path)

        if significant_improvement:
            print("Significant validation improvement; patience reset.")
        else:
            print(f"No significant improvement: {patience_counter}/{PATIENCE}")

        atomic_csv_save(pd.DataFrame(history), history_path)

        last_checkpoint = make_checkpoint(
            model, optimizer, scheduler, epoch, best_epoch, best_ndcg,
            best_validation, patience_reference, patience_counter,
            config, negative_rng, permutation_rng,
        )
        atomic_torch_save(last_checkpoint, last_path)

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    summary = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "version": "v1",
        "last_epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_ndcg20": float(best_ndcg),
        "best_validation": best_validation,
        "final_content_gate": float(model.content_gate().detach().cpu().item()),
        "final_patience_counter": int(patience_counter),
        "train_interactions": int(len(train)),
        "validation_interactions": int(len(validation)),
        "warm_items": int(len(warm_items)),
        "cold_validation_items": int(len(cold_val_items)),
        "cold_test_items": int(len(cold_test_items)),
        "validation_candidates": int(len(candidate_items)),
        "optimizer_updates_per_epoch": int(updates_per_epoch),
        "total_optimizer_updates": int(
            sum(int(x["optimizer_updates"]) for x in history)
        ),
        "total_training_time_seconds": float(time.time() - start_time),
        "early_stopping": bool(patience_counter >= PATIENCE),
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "history": str(history_path),
        "protocol_checks": protocol_stats,
    }

    atomic_json_save(summary, summary_path)
    atomic_json_save(best_validation, validation_results_path)

    print_section("COLD-START TRAINING COMPLETED")
    print(json.dumps(summary, indent=4, ensure_ascii=False))
    print("Best checkpoint:", best_path)
    print("Validation results:", validation_results_path)


if __name__ == "__main__":
    main()
