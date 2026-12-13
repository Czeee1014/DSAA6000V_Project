#!/usr/bin/env python3
"""
31_test_cold_start_lightgcn.py

Final Strict Item Cold-Start Test Evaluation for the model trained by:
    src/30_train_cold_start_lightgcn.py

Protocol:
- Load the best validation checkpoint only.
- Use the warm-only normalized graph from Protocol C.
- Rank only the content-eligible Cold Test candidate catalog.
- Evaluate against cold_test_interactions_content.csv.
- Do not load validation interactions or use test data for model selection.
- Verify warm/validation/test item partitions and cold graph isolation.
- Verify checkpoint content buffers match the current content artifacts.

Outputs:
    experiments/results/cold_start_lightgcn/cold_test_results.json
    experiments/results/cold_start_lightgcn/test_summary.json
    experiments/results/cold_start_lightgcn/test_user_metrics.csv
    experiments/results/cold_start_lightgcn/test_rank_distribution.csv

Important:
The test candidate set contains the content-eligible cold test items only.
The full cold_test_items partition may contain items without usable content;
those items are excluded from the content-based candidate catalog. The
reported metrics therefore describe recommendation over the eligible
content-bearing cold-test catalog, not all cold-test items.
"""

import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn


# ============================================================
# 1. Configuration
# ============================================================

N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBEDDING_DIM = 64
N_LAYERS = 3

EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]
RANK_DIAGNOSTIC_MAX = 100

SPLIT_DIR = Path("data/splits/cold_start_rebalanced")
TRAIN_FILE = SPLIT_DIR / "warm_train.csv"
TEST_FILE = SPLIT_DIR / "cold_test_interactions_content.csv"

WARM_ITEMS_FILE = SPLIT_DIR / "warm_items.csv"
COLD_VALIDATION_ITEMS_FILE = SPLIT_DIR / "cold_validation_items.csv"
COLD_TEST_ITEMS_FILE = SPLIT_DIR / "cold_test_items.csv"
COLD_TEST_CANDIDATES_FILE = SPLIT_DIR / "cold_test_candidates.csv"

GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

RESULT_DIR = Path("experiments/results/cold_start_lightgcn")
CHECKPOINT_FILE = RESULT_DIR / "best_model.pt"
TRAIN_SUMMARY_FILE = RESULT_DIR / "summary.json"

OUTPUT_RESULTS = RESULT_DIR / "cold_test_results.json"
OUTPUT_SUMMARY = RESULT_DIR / "test_summary.json"
OUTPUT_USER_METRICS = RESULT_DIR / "test_user_metrics.csv"
OUTPUT_RANK_DISTRIBUTION = RESULT_DIR / "test_rank_distribution.csv"


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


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


def choose_device():
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("Using CPU")
    return torch.device("cpu")


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_item_indices(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    candidates = [
        "item_idx", "item_index", "item_id_idx",
        "game_idx", "game_index",
    ]
    column = next((c for c in candidates if c in df.columns), None)

    if column is None:
        raise ValueError(
            f"No item index column in {path}. "
            f"Available columns: {list(df.columns)}"
        )

    values = pd.to_numeric(df[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} contains invalid item indices.")

    items = values.astype(np.int64).to_numpy()

    if len(items) == 0:
        raise ValueError(f"{name} is empty.")
    if items.min() < 0 or items.max() >= N_ITEMS:
        raise ValueError(f"{name} contains out-of-range item indices.")
    if len(np.unique(items)) != len(items):
        raise ValueError(f"{name} contains duplicate item indices.")

    return np.sort(items)


def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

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
        raise ValueError(f"{name}: user index out of range.")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item index out of range.")

    return df


def prepare_ground_truth(test):
    ground_truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in test.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(ground_truth), dtype=np.int64)
    return ground_truth, users


# ============================================================
# 3. Strict protocol and artifact validation
# ============================================================

def load_and_validate_inputs():
    required = [
        TRAIN_FILE,
        TEST_FILE,
        WARM_ITEMS_FILE,
        COLD_VALIDATION_ITEMS_FILE,
        COLD_TEST_ITEMS_FILE,
        COLD_TEST_CANDIDATES_FILE,
        GRAPH_FILE,
        CONTENT_EMBEDDINGS_FILE,
        CONTENT_FEATURES_FILE,
        CONTENT_CONFIG_FILE,
        CHECKPOINT_FILE,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Required test artifact missing: {path}")

    train = load_interactions(TRAIN_FILE, "Warm training interactions")
    test = load_interactions(TEST_FILE, "Cold test content interactions")

    warm_items = load_item_indices(WARM_ITEMS_FILE, "Warm items")
    cold_val_items = load_item_indices(
        COLD_VALIDATION_ITEMS_FILE, "Cold validation items"
    )
    cold_test_items = load_item_indices(
        COLD_TEST_ITEMS_FILE, "Cold test items"
    )
    candidates = load_item_indices(
        COLD_TEST_CANDIDATES_FILE, "Cold test candidates"
    )

    # Item partitions must be disjoint.
    warm_val_overlap = np.intersect1d(warm_items, cold_val_items)
    warm_test_overlap = np.intersect1d(warm_items, cold_test_items)
    val_test_overlap = np.intersect1d(cold_val_items, cold_test_items)

    if len(warm_val_overlap) or len(warm_test_overlap) or len(val_test_overlap):
        raise ValueError(
            "Strict item partition overlap detected: "
            f"warm-val={len(warm_val_overlap)}, "
            f"warm-test={len(warm_test_overlap)}, "
            f"val-test={len(val_test_overlap)}"
        )

    # Warm training interactions must contain only warm items.
    train_item_ids = np.sort(train.item_idx.unique().astype(np.int64))
    if not np.isin(train_item_ids, warm_items).all():
        raise ValueError("Warm training interactions contain non-warm items.")

    # Candidate catalog must be a subset of cold-test items.
    if not np.isin(candidates, cold_test_items).all():
        raise ValueError("Cold test candidates include non-test cold items.")

    # Test targets must be contained in the candidate catalog.
    target_items = np.sort(test.item_idx.unique().astype(np.int64))
    outside = np.setdiff1d(target_items, candidates)
    if len(outside):
        raise ValueError(
            f"{len(outside)} test target items are outside the candidate set. "
            f"Examples: {outside[:10].tolist()}"
        )

    # Every evaluated test user must have warm interaction history.
    warm_users = np.unique(train.user_idx.to_numpy(dtype=np.int64))
    test_users_unique = np.unique(test.user_idx.to_numpy(dtype=np.int64))
    users_without_warm_history = np.setdiff1d(test_users_unique, warm_users)

    if len(users_without_warm_history):
        raise ValueError(
            f"{len(users_without_warm_history)} test users lack warm history."
        )

    # Load content embeddings and verify alignment.
    with open(CONTENT_CONFIG_FILE, "r", encoding="utf-8") as f:
        content_config = json.load(f)

    if int(content_config.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content config num_items mismatch.")
    if int(content_config.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content config embedding dimension mismatch.")
    if content_config.get("row_alignment") != (
        "row index equals continuous item_idx"
    ):
        raise ValueError("Content embedding item_idx alignment is not confirmed.")

    content_embeddings = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )
    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)

    if content_embeddings.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(
            f"Content embedding shape {content_embeddings.shape}; "
            f"expected {(N_ITEMS, CONTENT_DIM)}."
        )
    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Content feature table has invalid shape/schema.")

    feature_indices = pd.to_numeric(
        features["item_idx"], errors="coerce"
    ).to_numpy()

    if not np.array_equal(feature_indices, np.arange(N_ITEMS)):
        raise ValueError("Content features are not aligned by item_idx.")
    if "has_any_content" not in features.columns:
        raise ValueError("Content features lack has_any_content.")

    has_content = features["has_any_content"].astype(bool).to_numpy()
    embedding_nonzero = np.linalg.norm(content_embeddings, axis=1) > 1e-12

    if not np.array_equal(has_content, embedding_nonzero):
        raise ValueError("Content flags disagree with embedding zero rows.")
    if not has_content[candidates].all():
        raise ValueError("Cold test candidate catalog contains items without content.")
    if not np.isfinite(content_embeddings).all():
        raise ValueError("Content embeddings contain NaN or Inf.")

    # Load graph and verify that all cold item nodes are isolated.
    graph = sp.load_npz(GRAPH_FILE).tocsr().astype(np.float32)
    expected_shape = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)

    if graph.shape != expected_shape:
        raise ValueError(
            f"Cold graph shape {graph.shape}; expected {expected_shape}."
        )
    if (graph - graph.T).nnz != 0:
        raise ValueError("Cold graph is not symmetric.")

    row_nnz = np.diff(graph.indptr)
    cold_val_edges = row_nnz[N_USERS + cold_val_items]
    cold_test_edges = row_nnz[N_USERS + cold_test_items]

    if np.any(cold_val_edges != 0):
        raise ValueError("Cold validation item nodes have graph edges.")
    if np.any(cold_test_edges != 0):
        raise ValueError("Cold test item nodes have graph edges.")

    # Build warm training matrix for protocol reporting and optional masking.
    train_matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (train.user_idx.to_numpy(), train.item_idx.to_numpy()),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    if train_matrix.nnz != len(train):
        raise ValueError("Warm training matrix nnz mismatch.")

    ground_truth, test_users = prepare_ground_truth(test)

    return {
        "train": train,
        "test": test,
        "warm_items": warm_items,
        "cold_val_items": cold_val_items,
        "cold_test_items": cold_test_items,
        "candidates": candidates,
        "content_embeddings": content_embeddings,
        "has_content": has_content,
        "content_config": content_config,
        "graph": graph,
        "train_matrix": train_matrix,
        "ground_truth": ground_truth,
        "test_users": test_users,
        "protocol": {
            "warm_items": int(len(warm_items)),
            "cold_validation_items": int(len(cold_val_items)),
            "cold_test_items": int(len(cold_test_items)),
            "cold_test_candidates": int(len(candidates)),
            "test_users": int(len(test_users)),
            "test_interactions": int(len(test)),
            "unique_test_target_items": int(len(target_items)),
            "targets_outside_candidates": 0,
            "warm_validation_overlap": 0,
            "warm_test_overlap": 0,
            "validation_test_overlap": 0,
            "cold_validation_graph_edges": 0,
            "cold_test_graph_edges": 0,
            "test_users_without_warm_history": 0,
        },
    }


# ============================================================
# 4. Model definition — exact architecture from script 30
# ============================================================

class ColdStartContentLightGCN(nn.Module):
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
            [self.user_embedding.weight, initial_items], dim=0
        )
        layer_embeddings = [all_embeddings]

        for _ in range(self.n_layers):
            all_embeddings = torch.sparse.mm(adjacency, all_embeddings)
            layer_embeddings.append(all_embeddings)

        final = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        return final[:self.n_users], final[self.n_users:]


# ============================================================
# 5. Load best validation checkpoint
# ============================================================

def load_model_and_graph(data, device):
    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {CHECKPOINT_FILE}")

    checkpoint = safe_torch_load(CHECKPOINT_FILE, device)
    config = checkpoint.get("config", {})

    expected_config = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_dimension": CONTENT_DIM,
        "embedding_dimension": EMBEDDING_DIM,
        "gcn_layers": N_LAYERS,
    }

    for key, expected in expected_config.items():
        actual = config.get(key)
        if actual != expected:
            raise ValueError(
                f"Checkpoint config mismatch for {key}: "
                f"{actual!r} != {expected!r}"
            )

    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[data["warm_items"]] = 1.0

    model = ColdStartContentLightGCN(
        N_USERS,
        N_ITEMS,
        CONTENT_DIM,
        EMBEDDING_DIM,
        N_LAYERS,
        data["content_embeddings"],
        data["has_content"].astype(np.float32),
        warm_mask,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # Ensure the checkpoint buffers are exactly aligned with current files.
    state = checkpoint["model_state_dict"]
    expected_buffers = {
        "content_embeddings": data["content_embeddings"],
        "content_mask": data["has_content"].astype(np.float32).reshape(-1, 1),
        "warm_item_mask": warm_mask.reshape(-1, 1),
    }

    buffer_checks = {}
    for key, expected in expected_buffers.items():
        actual = state[key].detach().cpu().numpy()
        matches = np.array_equal(actual, expected)
        buffer_checks[key] = bool(matches)
        if not matches:
            raise ValueError(f"Checkpoint buffer mismatch: {key}")

    graph = data["graph"].tocoo()
    indices = np.vstack([graph.row, graph.col]).astype(np.int64)
    values = graph.data.astype(np.float32, copy=False)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=data["graph"].shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    checkpoint_info = {
        "checkpoint": str(CHECKPOINT_FILE),
        "best_epoch": int(checkpoint["epoch"]),
        "best_validation_ndcg20": float(checkpoint["best_ndcg20"]),
        "best_validation": checkpoint.get("best_validation"),
        "content_gate": float(model.content_gate().detach().cpu().item()),
        "buffer_checks": buffer_checks,
        "checkpoint_sha256": sha256_file(CHECKPOINT_FILE),
    }

    return model, adjacency, checkpoint_info


# ============================================================
# 6. Test ranking and metric computation
# ============================================================

def dcg_from_hits(hits):
    return float(sum(
        hit / np.log2(rank + 2)
        for rank, hit in enumerate(hits)
    ))


@torch.no_grad()
def evaluate_test(model, adjacency, data, device):
    model.eval()

    print_section("COMPUTING FINAL COLD-START EMBEDDINGS")
    start_time = time.time()

    final_users, final_items = model.compute_embeddings(adjacency)

    if not torch.isfinite(final_users).all():
        raise ValueError("Non-finite final user embeddings.")
    if not torch.isfinite(final_items).all():
        raise ValueError("Non-finite final item embeddings.")

    if final_users.shape != (N_USERS, EMBEDDING_DIM):
        raise ValueError(f"Unexpected user embedding shape: {final_users.shape}")
    if final_items.shape != (N_ITEMS, EMBEDDING_DIM):
        raise ValueError(f"Unexpected item embedding shape: {final_items.shape}")

    candidates = data["candidates"]
    candidate_tensor = torch.as_tensor(
        candidates, dtype=torch.long, device=device
    )
    candidate_embeddings = final_items[candidate_tensor]

    print("User embeddings:", tuple(final_users.shape))
    print("Item embeddings:", tuple(final_items.shape))
    print("Cold test candidate embeddings:", tuple(candidate_embeddings.shape))
    print("Embedding computation time:", f"{time.time() - start_time:.2f}s")

    candidate_set = set(candidates.tolist())
    for user, targets in data["ground_truth"].items():
        if not targets.issubset(candidate_set):
            raise ValueError(
                f"Test targets for user {user} fall outside cold test candidates."
            )

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    per_user_rows = []

    rank_counts = np.zeros(RANK_DIAGNOSTIC_MAX + 1, dtype=np.int64)
    total_targets = 0
    score_min = float("inf")
    score_max = float("-inf")
    score_sum = 0.0
    score_sq_sum = 0.0
    score_count = 0
    users_with_score_ties = 0

    test_users = data["test_users"]

    for start in range(0, len(test_users), EVAL_BATCH_SIZE):
        batch_users = test_users[start:start + EVAL_BATCH_SIZE]
        users_tensor = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )

        # Rank only the cold-test candidate catalog.
        scores = final_users[users_tensor] @ candidate_embeddings.T

        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite user-candidate scores.")

        scores_np = scores.detach().cpu().numpy()

        for row, user in enumerate(batch_users):
            user_scores = scores_np[row]
            targets = data["ground_truth"][int(user)]

            # Stable deterministic ranking: score descending, item_idx ascending
            # for exact ties.
            order = np.lexsort((candidates, -user_scores))
            ranked_items = candidates[order]

            if len(np.unique(user_scores)) < len(user_scores):
                users_with_score_ties += 1

            score_min = min(score_min, float(user_scores.min()))
            score_max = max(score_max, float(user_scores.max()))
            score_sum += float(user_scores.sum(dtype=np.float64))
            score_sq_sum += float(
                np.square(user_scores, dtype=np.float64).sum()
            )
            score_count += len(user_scores)

            target_ranks = {}
            for rank, item in enumerate(ranked_items, start=1):
                item = int(item)
                if item in targets:
                    target_ranks[item] = rank

            if len(target_ranks) != len(targets):
                raise RuntimeError(
                    f"Not all test targets were ranked for user {user}."
                )

            total_targets += len(targets)
            for rank in target_ranks.values():
                if rank <= RANK_DIAGNOSTIC_MAX:
                    rank_counts[rank] += 1

            row_result = {
                "user_idx": int(user),
                "num_test_targets": int(len(targets)),
                "hits_at_10": int(sum(
                    rank <= 10 for rank in target_ranks.values()
                )),
                "hits_11_to_20": int(sum(
                    10 < rank <= 20 for rank in target_ranks.values()
                )),
                "hits_21_to_100": int(sum(
                    20 < rank <= 100 for rank in target_ranks.values()
                )),
                "hits_below_100": int(sum(
                    rank > 100 for rank in target_ranks.values()
                )),
            }

            for k in TOP_K:
                hits = [
                    1 if int(item) in targets else 0
                    for item in ranked_items[:k]
                ]

                recall = sum(hits) / len(targets)
                dcg = dcg_from_hits(hits)

                ideal_length = min(len(targets), k)
                idcg = float(sum(
                    1.0 / np.log2(rank + 2)
                    for rank in range(ideal_length)
                ))
                ndcg = dcg / idcg if idcg > 0 else 0.0

                recalls[k].append(recall)
                ndcgs[k].append(ndcg)

                row_result[f"Recall@{k}"] = recall
                row_result[f"NDCG@{k}"] = ndcg

            per_user_rows.append(row_result)

        processed = min(start + EVAL_BATCH_SIZE, len(test_users))
        print(
            f"\rCold test users: {processed:,}/{len(test_users):,}",
            end="",
            flush=True,
        )

    print()

    user_metrics = pd.DataFrame(per_user_rows)

    metrics = {
        "Recall@10": float(np.mean(recalls[10])),
        "NDCG@10": float(np.mean(ndcgs[10])),
        "Recall@20": float(np.mean(recalls[20])),
        "NDCG@20": float(np.mean(ndcgs[20])),
    }

    score_mean = score_sum / score_count
    score_variance = max(score_sq_sum / score_count - score_mean ** 2, 0.0)

    rank_distribution = []
    for rank in range(1, RANK_DIAGNOSTIC_MAX + 1):
        count = int(rank_counts[rank])
        rank_distribution.append({
            "rank": rank,
            "relevant_test_targets_at_rank": count,
            "fraction_of_all_test_targets": (
                count / total_targets if total_targets else 0.0
            ),
        })

    rank_summary = {
        "total_test_targets": int(total_targets),
        "targets_ranked_top10": int(rank_counts[1:11].sum()),
        "targets_ranked_11_to_20": int(rank_counts[11:21].sum()),
        "targets_ranked_21_to_100": int(rank_counts[21:101].sum()),
        "targets_ranked_below_100": int(
            total_targets - rank_counts[1:101].sum()
        ),
    }

    score_diagnostics = {
        "score_min": score_min,
        "score_max": score_max,
        "score_mean": score_mean,
        "score_std": float(np.sqrt(score_variance)),
        "score_values_evaluated": int(score_count),
        "users_with_exact_score_ties": int(users_with_score_ties),
        "users_evaluated": int(len(test_users)),
    }

    return (
        metrics,
        user_metrics,
        pd.DataFrame(rank_distribution),
        rank_summary,
        score_diagnostics,
    )


# ============================================================
# 7. Main
# ============================================================

def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    start_time = time.time()

    print_section("LOADING STRICT COLD-START TEST DATA")
    data = load_and_validate_inputs()

    print("Warm training interactions:", f"{len(data['train']):,}")
    print("Cold test content interactions:", f"{len(data['test']):,}")
    print("Warm items:", f"{len(data['warm_items']):,}")
    print("Cold validation items:", f"{len(data['cold_val_items']):,}")
    print("Cold test items:", f"{len(data['cold_test_items']):,}")
    print("Cold test candidates:", f"{len(data['candidates']):,}")
    print("Test users:", f"{len(data['test_users']):,}")
    print("Test targets outside candidates: 0")
    print("Warm/test item overlap: 0")
    print("Validation/test item overlap: 0")
    print("Cold test graph edges: 0")

    print_section("LOADING BEST VALIDATION CHECKPOINT")
    model, adjacency, checkpoint_info = load_model_and_graph(data, device)

    print("Checkpoint:", checkpoint_info["checkpoint"])
    print("Best Epoch:", checkpoint_info["best_epoch"])
    print(
        "Best Validation NDCG@20:",
        f"{checkpoint_info['best_validation_ndcg20']:.9f}",
    )
    print("Content Gate:", f"{checkpoint_info['content_gate']:.6f}")
    print("Checkpoint buffer checks:", checkpoint_info["buffer_checks"])
    print("Checkpoint weights loaded successfully.")

    print_section("RUNNING FINAL COLD-START TEST")
    (
        metrics,
        user_metrics,
        rank_distribution,
        rank_summary,
        score_diagnostics,
    ) = evaluate_test(model, adjacency, data, device)

    test_results = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "protocol": "Strict Item Cold-Start",
        "checkpoint": checkpoint_info["checkpoint"],
        "best_epoch": checkpoint_info["best_epoch"],
        "best_validation_ndcg20": checkpoint_info["best_validation_ndcg20"],
        "content_gate": checkpoint_info["content_gate"],
        "users_evaluated": int(len(data["test_users"])),
        "test_interactions": int(len(data["test"])),
        "unique_test_target_items": int(data["test"].item_idx.nunique()),
        "warm_items": int(len(data["warm_items"])),
        "cold_test_items_total": int(len(data["cold_test_items"])),
        "cold_test_candidates_with_content": int(len(data["candidates"])),
        "cold_test_items_without_content": int(
            len(data["cold_test_items"]) - len(data["candidates"])
        ),
        "evaluation": (
            "Full ranking over the 890 content-eligible Cold Test candidates"
        ),
        "masking": (
            "No cold candidate is in warm training; warm training interactions "
            "are not part of the cold candidate catalog"
        ),
        "target_policy": (
            "All targets in cold_test_interactions_content.csv are evaluated; "
            "all are required to belong to the cold-test content candidate set"
        ),
        "checkpoint_buffer_checks": checkpoint_info["buffer_checks"],
        "checkpoint_sha256": checkpoint_info["checkpoint_sha256"],
        "content_embedding_model": data["content_config"].get("model_name"),
        "protocol_checks": data["protocol"],
        "rank_summary": rank_summary,
        "score_diagnostics": score_diagnostics,
        **metrics,
        "runtime_seconds": float(time.time() - start_time),
    }

    # Preserve training summary metadata for traceability.
    if TRAIN_SUMMARY_FILE.exists():
        with open(TRAIN_SUMMARY_FILE, "r", encoding="utf-8") as f:
            training_summary = json.load(f)
        test_results["training_summary_best_epoch"] = training_summary.get(
            "best_epoch"
        )
        test_results["training_summary_best_validation_ndcg20"] = (
            training_summary.get("best_validation_ndcg20")
        )

    test_summary = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "validation_checkpoint": {
            "best_epoch": checkpoint_info["best_epoch"],
            "best_validation_ndcg20": checkpoint_info[
                "best_validation_ndcg20"
            ],
            "best_validation_metrics": checkpoint_info["best_validation"],
        },
        "test": test_results,
        "interpretation_note": (
            "Metrics apply to the content-eligible cold-test candidate catalog, "
            "not to all 1,005 cold-test items."
        ),
    }

    atomic_json_save(test_results, OUTPUT_RESULTS)
    atomic_json_save(test_summary, OUTPUT_SUMMARY)
    atomic_csv_save(user_metrics, OUTPUT_USER_METRICS)
    atomic_csv_save(rank_distribution, OUTPUT_RANK_DISTRIBUTION)

    print_section("FINAL COLD-START TEST RESULTS")
    print(json.dumps(test_results, indent=4, ensure_ascii=False))

    print_section("TEST TARGET RANK DISTRIBUTION")
    print(json.dumps(rank_summary, indent=4, ensure_ascii=False))

    print_section("TEST EVALUATION COMPLETED")
    print("Saved:", OUTPUT_RESULTS)
    print("Saved:", OUTPUT_SUMMARY)
    print("Saved:", OUTPUT_USER_METRICS)
    print("Saved:", OUTPUT_RANK_DISTRIBUTION)
    print("Total runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
