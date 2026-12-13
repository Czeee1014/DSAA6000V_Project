#!/usr/bin/env python3
"""
32_audit_cold_start_checkpoint.py

Independent audit of the best Strict Item Cold-Start checkpoint.

This script does NOT train or modify any model. It:
1. Loads the saved best checkpoint from script 30.
2. Reconstructs the same Cold-Start Content-Enhanced LightGCN architecture.
3. Verifies warm/cold item separation and cold-node graph isolation.
4. Recomputes Cold Validation full-ranking metrics independently.
5. Repeats evaluation to check deterministic reproducibility.
6. Reports relevant-item rank distribution, score diagnostics, and
   collaborative-vs-content representation norms.
7. Saves an audit report and per-user/rank diagnostics.

Inputs:
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/cold_validation_interactions_content.csv
    data/splits/cold_start_rebalanced/warm_items.csv
    data/splits/cold_start_rebalanced/cold_validation_items.csv
    data/splits/cold_start_rebalanced/cold_test_items.csv
    data/splits/cold_start_rebalanced/cold_validation_candidates.csv
    data/graphs/cold_start/normalized_adjacency.npz
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    experiments/results/cold_start_lightgcn/best_model.pt
    experiments/results/cold_start_lightgcn/summary.json

Outputs:
    experiments/results/cold_start_lightgcn/audit/
        audit_report.json
        user_metric_reproduction.csv
        relevant_rank_distribution.csv
        score_diagnostics.json

No test interactions or test targets are loaded.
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
# 1. Paths and fixed experiment dimensions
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
VALIDATION_FILE = SPLIT_DIR / "cold_validation_interactions_content.csv"
WARM_ITEMS_FILE = SPLIT_DIR / "warm_items.csv"
COLD_VALIDATION_ITEMS_FILE = SPLIT_DIR / "cold_validation_items.csv"
COLD_TEST_ITEMS_FILE = SPLIT_DIR / "cold_test_items.csv"
VALIDATION_CANDIDATES_FILE = SPLIT_DIR / "cold_validation_candidates.csv"

GRAPH_FILE = Path("data/graphs/cold_start/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

RESULT_DIR = Path("experiments/results/cold_start_lightgcn")
CHECKPOINT_FILE = RESULT_DIR / "best_model.pt"
TRAIN_SUMMARY_FILE = RESULT_DIR / "summary.json"

AUDIT_DIR = RESULT_DIR / "audit"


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
    col = next((x for x in candidates if x in df.columns), None)
    if col is None:
        raise ValueError(f"No item index column in {path}: {list(df.columns)}")

    values = pd.to_numeric(df[col], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} contains missing item indices.")

    items = values.astype(np.int64).to_numpy()
    if len(items) == 0:
        raise ValueError(f"{name} is empty.")
    if items.min() < 0 or items.max() >= N_ITEMS:
        raise ValueError(f"{name} item index out of range.")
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
        raise ValueError(f"Duplicate pairs in {name}.")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"{name}: user index out of range.")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item index out of range.")
    return df


# ============================================================
# 3. Exact architecture from script 30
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
# 4. Load all audit inputs, excluding test interactions
# ============================================================

def load_inputs():
    for path in [
        TRAIN_FILE,
        VALIDATION_FILE,
        WARM_ITEMS_FILE,
        COLD_VALIDATION_ITEMS_FILE,
        COLD_TEST_ITEMS_FILE,
        VALIDATION_CANDIDATES_FILE,
        GRAPH_FILE,
        CONTENT_EMBEDDINGS_FILE,
        CONTENT_FEATURES_FILE,
        CONTENT_CONFIG_FILE,
        CHECKPOINT_FILE,
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Required audit input missing: {path}")

    train = load_interactions(TRAIN_FILE, "Warm training interactions")
    validation = load_interactions(
        VALIDATION_FILE, "Cold validation content interactions"
    )

    warm_items = load_item_indices(WARM_ITEMS_FILE, "Warm items")
    cold_val_items = load_item_indices(
        COLD_VALIDATION_ITEMS_FILE, "Cold validation items"
    )
    cold_test_items = load_item_indices(
        COLD_TEST_ITEMS_FILE, "Cold test items"
    )
    candidates = load_item_indices(
        VALIDATION_CANDIDATES_FILE, "Cold validation candidates"
    )

    with open(CONTENT_CONFIG_FILE, encoding="utf-8") as f:
        content_cfg = json.load(f)

    if int(content_cfg.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content config num_items mismatch.")
    if int(content_cfg.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content config dimension mismatch.")
    if content_cfg.get("row_alignment") != "row index equals continuous item_idx":
        raise ValueError("Content embedding alignment is not confirmed.")

    content = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )
    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)

    if content.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content matrix shape: {content.shape}")
    if len(features) != N_ITEMS or "item_idx" not in features:
        raise ValueError("Invalid content feature table.")
    indices = pd.to_numeric(features.item_idx, errors="coerce").to_numpy()
    if not np.array_equal(indices, np.arange(N_ITEMS)):
        raise ValueError("Content feature table is not item_idx-aligned.")

    has_content = features["has_any_content"].astype(bool).to_numpy()
    embedding_nonzero = np.linalg.norm(content, axis=1) > 1e-12
    if not np.array_equal(has_content, embedding_nonzero):
        raise ValueError("Content flags disagree with embedding zero rows.")

    if not has_content[candidates].all():
        raise ValueError("Validation candidate set includes items without content.")
    if not np.isin(candidates, cold_val_items).all():
        raise ValueError("Validation candidates contain non-validation cold items.")
    if not np.isin(validation.item_idx.unique(), candidates).all():
        raise ValueError("Validation targets exist outside candidate set.")

    # Strict item separation.
    if np.intersect1d(warm_items, cold_val_items).size:
        raise ValueError("Warm/validation item overlap.")
    if np.intersect1d(warm_items, cold_test_items).size:
        raise ValueError("Warm/test item overlap.")
    if np.intersect1d(cold_val_items, cold_test_items).size:
        raise ValueError("Validation/test item overlap.")

    if not np.isin(train.item_idx.unique(), warm_items).all():
        raise ValueError("Warm training file contains non-warm items.")

    # Every validation user must have at least one warm training interaction.
    warm_users = np.unique(train.user_idx.to_numpy(dtype=np.int64))
    val_users = np.unique(validation.user_idx.to_numpy(dtype=np.int64))
    no_warm_history = np.setdiff1d(val_users, warm_users)
    if len(no_warm_history):
        raise ValueError(
            f"{len(no_warm_history)} validation users lack warm history."
        )

    graph = sp.load_npz(GRAPH_FILE).tocsr().astype(np.float32)
    expected = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)
    if graph.shape != expected:
        raise ValueError(f"Graph shape {graph.shape}; expected {expected}.")
    if (graph - graph.T).nnz != 0:
        raise ValueError("Cold-start graph is not symmetric.")

    # Check all cold-validation and cold-test item rows are truly isolated.
    row_nnz = np.diff(graph.indptr)
    cold_val_edges = row_nnz[N_USERS + cold_val_items]
    cold_test_edges = row_nnz[N_USERS + cold_test_items]
    if np.any(cold_val_edges != 0):
        raise ValueError("Cold validation item has graph edges.")
    if np.any(cold_test_edges != 0):
        raise ValueError("Cold test item has graph edges.")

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

    ground_truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in validation.groupby("user_idx", sort=False)
    }
    eval_users = np.asarray(sorted(ground_truth), dtype=np.int64)

    return {
        "train": train,
        "validation": validation,
        "warm_items": warm_items,
        "cold_val_items": cold_val_items,
        "cold_test_items": cold_test_items,
        "candidates": candidates,
        "content": content,
        "has_content": has_content,
        "content_config": content_cfg,
        "graph": graph,
        "train_matrix": train_matrix,
        "ground_truth": ground_truth,
        "eval_users": eval_users,
    }


# ============================================================
# 5. Load model and graph
# ============================================================

def load_model_and_graph(data, device):
    checkpoint = safe_torch_load(CHECKPOINT_FILE, device)
    cfg = checkpoint.get("config", {})

    expected_cfg = {
        "model": "Cold-Start Content-Enhanced LightGCN",
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_dimension": CONTENT_DIM,
        "embedding_dimension": EMBEDDING_DIM,
        "gcn_layers": N_LAYERS,
    }
    for key, expected in expected_cfg.items():
        if cfg.get(key) != expected:
            raise ValueError(
                f"Checkpoint config mismatch for {key}: "
                f"{cfg.get(key)!r} != {expected!r}"
            )

    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[data["warm_items"]] = 1.0

    model = ColdStartContentLightGCN(
        N_USERS,
        N_ITEMS,
        CONTENT_DIM,
        EMBEDDING_DIM,
        N_LAYERS,
        data["content"],
        data["has_content"].astype(np.float32),
        warm_mask,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    # Verify checkpoint's persistent buffers match current data files.
    state = checkpoint["model_state_dict"]
    checks = {
        "content_embeddings": data["content"],
        "content_mask": data["has_content"].astype(np.float32).reshape(-1, 1),
        "warm_item_mask": warm_mask.reshape(-1, 1),
    }
    buffer_checks = {}
    for key, expected in checks.items():
        actual = state[key].detach().cpu().numpy()
        matches = np.array_equal(actual, expected)
        buffer_checks[key] = bool(matches)
        if not matches:
            raise ValueError(f"Checkpoint buffer does not match current input: {key}")

    scipy_graph = data["graph"].tocoo()
    indices = np.vstack([scipy_graph.row, scipy_graph.col]).astype(np.int64)
    values = scipy_graph.data.astype(np.float32, copy=False)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=data["graph"].shape,
        dtype=torch.float32,
        device=device,
    ).coalesce()

    return model, adjacency, checkpoint, buffer_checks


# ============================================================
# 6. Independent ranking metrics and diagnostics
# ============================================================

def dcg_from_hits(hits):
    return float(sum(
        hit / np.log2(rank + 2)
        for rank, hit in enumerate(hits)
    ))


def ndcg_from_ranked(ranked_items, truth, k):
    hits = [1 if int(item) in truth else 0 for item in ranked_items[:k]]
    dcg = dcg_from_hits(hits)
    ideal_len = min(len(truth), k)
    idcg = float(sum(
        1.0 / np.log2(rank + 2)
        for rank in range(ideal_len)
    ))
    return dcg / idcg if idcg > 0 else 0.0


@torch.no_grad()
def evaluate_once(model, adjacency, data, device, run_label):
    user_emb, item_emb = model.compute_embeddings(adjacency)

    if not torch.isfinite(user_emb).all():
        raise ValueError("Non-finite final user embeddings.")
    if not torch.isfinite(item_emb).all():
        raise ValueError("Non-finite final item embeddings.")

    candidate_items = data["candidates"]
    candidate_tensor = torch.as_tensor(
        candidate_items, dtype=torch.long, device=device
    )
    candidate_emb = item_emb[candidate_tensor]

    candidate_set = set(candidate_items.tolist())
    for user, targets in data["ground_truth"].items():
        if not targets.issubset(candidate_set):
            raise ValueError(f"User {user} has validation targets outside candidates.")

    per_user = []
    rank_counts = np.zeros(RANK_DIAGNOSTIC_MAX + 1, dtype=np.int64)
    total_relevant = 0
    total_relevant_ranked = 0
    score_min = float("inf")
    score_max = float("-inf")
    score_sum = 0.0
    score_sq_sum = 0.0
    score_count = 0
    tie_rows = 0

    all_recalls = {k: [] for k in TOP_K}
    all_ndcgs = {k: [] for k in TOP_K}

    eval_users = data["eval_users"]

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )
        scores = user_emb[users_t] @ candidate_emb.T

        if not torch.isfinite(scores).all():
            raise ValueError("Non-finite candidate scores.")

        scores_np = scores.detach().cpu().numpy()

        for row, user in enumerate(batch_users):
            row_scores = scores_np[row]
            truth = data["ground_truth"][int(user)]

            # Stable descending order; item_idx breaks exact score ties.
            order = np.lexsort((candidate_items, -row_scores))
            ranked_items = candidate_items[order]

            # Score diagnostics across all user-candidate pairs.
            score_min = min(score_min, float(row_scores.min()))
            score_max = max(score_max, float(row_scores.max()))
            score_sum += float(row_scores.sum(dtype=np.float64))
            score_sq_sum += float(np.square(row_scores, dtype=np.float64).sum())
            score_count += len(row_scores)

            if len(np.unique(row_scores)) < len(row_scores):
                tie_rows += 1

            # Rank all validation targets within this user's candidate ranking.
            rank_position = {
                int(item): rank + 1
                for rank, item in enumerate(ranked_items)
                if int(item) in truth
            }

            if len(rank_position) != len(truth):
                missing = truth.difference(rank_position)
                raise RuntimeError(
                    f"Some validation targets were not ranked for user {user}: "
                    f"{list(missing)[:5]}"
                )

            total_relevant += len(truth)
            for target in truth:
                rank = rank_position[int(target)]
                total_relevant_ranked += 1
                if rank <= RANK_DIAGNOSTIC_MAX:
                    rank_counts[rank] += 1

            row_result = {
                "user_idx": int(user),
                "num_targets": int(len(truth)),
                "hits_at_10": int(sum(rank <= 10 for rank in rank_position.values())),
                "hits_11_to_20": int(sum(
                    10 < rank <= 20 for rank in rank_position.values()
                )),
                "hits_21_to_100": int(sum(
                    20 < rank <= 100 for rank in rank_position.values()
                )),
            }

            for k in TOP_K:
                hits = [1 if int(item) in truth else 0 for item in ranked_items[:k]]
                recall = sum(hits) / len(truth)
                ndcg = ndcg_from_ranked(ranked_items, truth, k)
                all_recalls[k].append(recall)
                all_ndcgs[k].append(ndcg)
                row_result[f"Recall@{k}"] = recall
                row_result[f"NDCG@{k}"] = ndcg

            per_user.append(row_result)

        done = min(start + EVAL_BATCH_SIZE, len(eval_users))
        print(
            f"\r{run_label}: {done:,}/{len(eval_users):,} users",
            end="",
            flush=True,
        )

    print()

    per_user_df = pd.DataFrame(per_user)
    metrics = {}
    for k in TOP_K:
        metrics[f"Recall@{k}"] = float(np.mean(all_recalls[k]))
        metrics[f"NDCG@{k}"] = float(np.mean(all_ndcgs[k]))

    score_mean = score_sum / score_count
    score_var = max(score_sq_sum / score_count - score_mean ** 2, 0.0)

    rank_distribution = []
    for rank in range(1, RANK_DIAGNOSTIC_MAX + 1):
        count = int(rank_counts[rank])
        rank_distribution.append({
            "rank": rank,
            "relevant_targets_at_rank": count,
            "fraction_of_all_validation_targets": (
                count / total_relevant if total_relevant else 0.0
            ),
        })

    rank_summary = {
        "total_validation_targets": int(total_relevant),
        "targets_ranked_top10": int(rank_counts[1:11].sum()),
        "targets_ranked_11_to_20": int(rank_counts[11:21].sum()),
        "targets_ranked_21_to_100": int(rank_counts[21:101].sum()),
        "targets_ranked_below_100": int(
            total_relevant - rank_counts[1:101].sum()
        ),
        "macro_recall_at_10_from_rank_counts": float(
            np.mean(all_recalls[10])
        ),
        "macro_recall_at_20_from_rank_counts": float(
            np.mean(all_recalls[20])
        ),
    }

    score_diagnostics = {
        "score_min": score_min,
        "score_max": score_max,
        "score_mean": score_mean,
        "score_std": float(np.sqrt(score_var)),
        "score_values_evaluated": int(score_count),
        "users_with_exact_score_ties": int(tie_rows),
        "users_evaluated": int(len(eval_users)),
    }

    return metrics, per_user_df, pd.DataFrame(rank_distribution), rank_summary, score_diagnostics


# ============================================================
# 7. Representation contribution diagnostics
# ============================================================

@torch.no_grad()
def representation_diagnostics(model, adjacency, data):
    gate = float(model.content_gate().cpu().item())

    projected_all = model.content_projection(model.content_embeddings)
    projected_masked = projected_all * model.content_mask

    warm = data["warm_items"]
    cold_val = data["cold_val_items"]
    cold_test = data["cold_test_items"]
    warm_mask = model.warm_item_mask.squeeze(1).bool()

    cf_all = model.item_embedding.weight
    cf_warm = cf_all[warm_mask]

    content_warm = gate * projected_masked[
        torch.as_tensor(warm, dtype=torch.long, device=projected_masked.device)
    ]
    content_cold_val = gate * projected_masked[
        torch.as_tensor(cold_val, dtype=torch.long, device=projected_masked.device)
    ]
    content_cold_test = gate * projected_masked[
        torch.as_tensor(cold_test, dtype=torch.long, device=projected_masked.device)
    ]

    final_users, final_items = model.compute_embeddings(adjacency)

    def norm_stats(tensor):
        norms = torch.linalg.vector_norm(tensor, dim=1)
        return {
            "frobenius_norm": float(torch.linalg.vector_norm(tensor).cpu().item()),
            "mean_row_l2_norm": float(norms.mean().cpu().item()),
            "median_row_l2_norm": float(norms.median().cpu().item()),
            "min_row_l2_norm": float(norms.min().cpu().item()),
            "max_row_l2_norm": float(norms.max().cpu().item()),
        }

    # Isolated cold nodes should only retain layer-0 representation in mean aggregation.
    expected_cold_val_final = content_cold_val / (N_LAYERS + 1)
    actual_cold_val_final = final_items[
        torch.as_tensor(cold_val, dtype=torch.long, device=final_items.device)
    ]

    isolation_error = torch.max(
        torch.abs(actual_cold_val_final - expected_cold_val_final)
    ).item()

    cf_norm = torch.linalg.vector_norm(cf_warm).item()
    content_warm_norm = torch.linalg.vector_norm(content_warm).item()
    content_cold_norm = torch.linalg.vector_norm(content_cold_val).item()

    return {
        "content_gate": gate,
        "warm_collaborative_item_embeddings": norm_stats(cf_warm),
        "warm_projected_content_contribution": norm_stats(content_warm),
        "cold_validation_content_contribution": norm_stats(content_cold_val),
        "cold_test_content_contribution": norm_stats(content_cold_test),
        "warm_content_to_cf_frobenius_ratio": (
            float(content_warm_norm / cf_norm) if cf_norm > 0 else None
        ),
        "cold_validation_content_frobenius_norm": float(content_cold_norm),
        "final_user_embeddings": norm_stats(final_users),
        "final_item_embeddings": norm_stats(final_items),
        "cold_isolation_expected_final_scale": 1.0 / (N_LAYERS + 1),
        "cold_validation_final_embedding_isolation_max_abs_error": float(
            isolation_error
        ),
    }


# ============================================================
# 8. Main
# ============================================================

def main():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device()
    start_time = time.time()

    print_section("LOADING STRICT COLD-START AUDIT INPUTS")
    data = load_inputs()

    print("Warm interactions:", f"{len(data['train']):,}")
    print("Validation interactions:", f"{len(data['validation']):,}")
    print("Warm items:", len(data["warm_items"]))
    print("Cold validation items:", len(data["cold_val_items"]))
    print("Cold test items:", len(data["cold_test_items"]))
    print("Validation candidates:", len(data["candidates"]))
    print("Validation users:", len(data["eval_users"]))
    print("Warm/validation overlap: 0")
    print("Warm/test overlap: 0")
    print("Validation/test overlap: 0")
    print("Validation targets outside candidates: 0")

    print_section("LOADING BEST CHECKPOINT")
    model, adjacency, checkpoint, buffer_checks = load_model_and_graph(
        data, device
    )

    print("Checkpoint epoch:", int(checkpoint["epoch"]))
    print("Checkpoint best NDCG@20:", float(checkpoint["best_ndcg20"]))
    print("Checkpoint buffer checks:", buffer_checks)

    print_section("REPRESENTATION CONTRIBUTION AUDIT")
    representation = representation_diagnostics(model, adjacency, data)
    print(json.dumps(representation, indent=4, ensure_ascii=False))

    print_section("INDEPENDENT VALIDATION REPRODUCTION — RUN 1")
    run1 = evaluate_once(
        model, adjacency, data, device, "Validation run 1"
    )

    print_section("INDEPENDENT VALIDATION REPRODUCTION — RUN 2")
    run2 = evaluate_once(
        model, adjacency, data, device, "Validation run 2"
    )

    metrics1, per_user1, rank_df1, rank_summary1, scores1 = run1
    metrics2, per_user2, rank_df2, rank_summary2, scores2 = run2

    reproducibility = {}
    for key in metrics1:
        diff = abs(metrics1[key] - metrics2[key])
        reproducibility[key] = {
            "run_1": metrics1[key],
            "run_2": metrics2[key],
            "absolute_difference": diff,
            "deterministic_within_1e-8": bool(diff <= 1e-8),
        }

    if not np.array_equal(
        per_user1["user_idx"].to_numpy(),
        per_user2["user_idx"].to_numpy(),
    ):
        raise RuntimeError("Evaluation user order differs between repeated runs.")

    per_user1.to_csv(
        AUDIT_DIR / "user_metric_reproduction.csv",
        index=False,
    )
    rank_df1.to_csv(
        AUDIT_DIR / "relevant_rank_distribution.csv",
        index=False,
    )
    atomic_json_save(
        scores1,
        AUDIT_DIR / "score_diagnostics.json",
    )

    # Compare independent recomputation with checkpoint-stored best metrics.
    stored = checkpoint.get("best_validation", {})
    stored_comparison = {}
    for key in ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20"]:
        stored_value = float(stored[key])
        recomputed_value = float(metrics1[key])
        stored_comparison[key] = {
            "checkpoint_stored": stored_value,
            "independently_recomputed": recomputed_value,
            "absolute_difference": abs(stored_value - recomputed_value),
            "matches_within_1e-6": bool(
                abs(stored_value - recomputed_value) <= 1e-6
            ),
        }

    report = {
        "audit": "Strict Item Cold-Start Checkpoint Audit",
        "checkpoint": str(CHECKPOINT_FILE),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_best_ndcg20": float(checkpoint["best_ndcg20"]),
        "protocol": {
            "warm_items": int(len(data["warm_items"])),
            "cold_validation_items": int(len(data["cold_val_items"])),
            "cold_test_items": int(len(data["cold_test_items"])),
            "validation_candidates": int(len(data["candidates"])),
            "validation_users": int(len(data["eval_users"])),
            "validation_interactions": int(len(data["validation"])),
            "warm_validation_overlap": 0,
            "warm_test_overlap": 0,
            "validation_test_overlap": 0,
            "validation_targets_outside_candidates": 0,
            "cold_validation_graph_edges": 0,
            "cold_test_graph_edges": 0,
        },
        "checkpoint_buffer_checks": buffer_checks,
        "independent_validation_metrics_run_1": metrics1,
        "independent_validation_metrics_run_2": metrics2,
        "reproducibility": reproducibility,
        "checkpoint_metric_reproduction": stored_comparison,
        "relevant_rank_summary": rank_summary1,
        "score_diagnostics": scores1,
        "representation_diagnostics": representation,
        "input_sha256": {
            "checkpoint": sha256_file(CHECKPOINT_FILE),
            "content_embeddings": sha256_file(CONTENT_EMBEDDINGS_FILE),
            "warm_train": sha256_file(TRAIN_FILE),
            "validation_interactions": sha256_file(VALIDATION_FILE),
        },
        "runtime_seconds": float(time.time() - start_time),
    }

    atomic_json_save(report, AUDIT_DIR / "audit_report.json")

    print_section("INDEPENDENT METRIC REPRODUCTION")
    print(json.dumps(stored_comparison, indent=4, ensure_ascii=False))

    print_section("RELEVANT TARGET RANK DISTRIBUTION")
    print(json.dumps(rank_summary1, indent=4, ensure_ascii=False))

    print_section("DETERMINISM CHECK")
    print(json.dumps(reproducibility, indent=4, ensure_ascii=False))

    print_section("AUDIT COMPLETED")
    print("Report:", AUDIT_DIR / "audit_report.json")
    print("Per-user metrics:", AUDIT_DIR / "user_metric_reproduction.csv")
    print("Rank distribution:", AUDIT_DIR / "relevant_rank_distribution.csv")
    print("Score diagnostics:", AUDIT_DIR / "score_diagnostics.json")
    print("Runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
