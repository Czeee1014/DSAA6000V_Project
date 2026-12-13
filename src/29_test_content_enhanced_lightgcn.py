#!/usr/bin/env python3
"""Standard full-ranking Test Evaluation for Content-Enhanced LightGCN (script 28)."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn

N_USERS, N_ITEMS = 68403, 10050
CONTENT_DIM, EMBEDDING_DIM, N_LAYERS = 384, 64, 3
EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]

TRAIN_FILE = Path("data/splits/standard/train.csv")
TEST_FILE = Path("data/splits/standard/test.csv")
GRAPH_FILE = Path("data/graphs/standard/normalized_adjacency.npz")

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

RESULT_DIR = Path("experiments/results/content_enhanced_lightgcn")
BEST_CHECKPOINT = RESULT_DIR / "best_model.pt"
TRAIN_CONFIG_FILE = RESULT_DIR / "config.json"
TRAIN_SUMMARY_FILE = RESULT_DIR / "summary.json"
VALIDATION_FILE = RESULT_DIR / "validation_results.json"


def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def atomic_json_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def choose_device():
    if torch.cuda.is_available():
        print("Using GPU:", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    print("Using CPU")
    return torch.device("cpu")


def safe_torch_load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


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


def check_train_test_disjoint(train, test):
    train_keys = np.sort(
        train.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + train.item_idx.to_numpy(dtype=np.int64)
    )
    test_keys = (
        test.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + test.item_idx.to_numpy(dtype=np.int64)
    )
    pos = np.searchsorted(train_keys, test_keys)
    valid = pos < len(train_keys)
    overlap = np.zeros(len(test_keys), dtype=bool)
    overlap[valid] = train_keys[pos[valid]] == test_keys[valid]
    if overlap.any():
        raise ValueError(f"Train-test leakage: {int(overlap.sum())} pairs.")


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
        raise ValueError("Training matrix nnz mismatch.")
    return matrix


def prepare_ground_truth(test):
    truth = {
        int(u): set(g.item_idx.astype(int).tolist())
        for u, g in test.groupby("user_idx", sort=False)
    }
    return truth, np.asarray(sorted(truth), dtype=np.int64)


def load_content():
    for p in [CONTENT_EMBEDDINGS_FILE, CONTENT_FEATURES_FILE, CONTENT_CONFIG_FILE]:
        if not p.exists():
            raise FileNotFoundError(f"Missing content artifact: {p}")

    with open(CONTENT_CONFIG_FILE, encoding="utf-8") as f:
        cfg = json.load(f)

    if int(cfg.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content config num_items mismatch.")
    if int(cfg.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content config embedding dimension mismatch.")
    if cfg.get("row_alignment") != "row index equals continuous item_idx":
        raise ValueError("Content vectors are not confirmed item_idx-aligned.")

    embeddings = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )
    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)

    if embeddings.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content matrix shape: {embeddings.shape}")
    if len(features) != N_ITEMS or "item_idx" not in features:
        raise ValueError("Invalid content feature table.")
    idx = pd.to_numeric(features["item_idx"], errors="coerce").to_numpy()
    if not np.array_equal(idx, np.arange(N_ITEMS)):
        raise ValueError("Content feature rows are not aligned by item_idx.")
    if "has_any_content" not in features:
        raise ValueError("Missing has_any_content flag.")

    mask = features["has_any_content"].astype(bool).to_numpy()
    nonzero = np.linalg.norm(embeddings, axis=1) > 1e-12
    if not np.array_equal(mask, nonzero):
        raise ValueError("Content mask disagrees with embedding zero rows.")
    if not np.isfinite(embeddings).all():
        raise ValueError("Content embeddings contain NaN or Inf.")
    return embeddings, mask, cfg


def load_graph(device):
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
    adj = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected,
        dtype=torch.float32,
        device=device,
    ).coalesce()
    print("Graph shape:", tuple(adj.shape))
    print("Graph NNZ:", f"{adj._nnz():,}")
    return adj


# This class must match the class and state-dict names in script 28.
class ContentEnhancedLightGCN(nn.Module):
    def __init__(
        self, n_users, n_items, content_dim, embedding_dim, n_layers,
        content_embeddings, content_mask
    ):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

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
        self.content_projection = nn.Linear(content_dim, embedding_dim, bias=False)
        self.content_gate_logit = nn.Parameter(torch.tensor(-2.1972246))

    def content_gate(self):
        return torch.sigmoid(self.content_gate_logit)

    def initial_item_embeddings(self):
        projected = self.content_projection(self.content_embeddings)
        projected = projected * self.content_mask
        return self.item_embedding.weight + self.content_gate() * projected

    def compute_embeddings(self, adjacency):
        initial_items = self.initial_item_embeddings()
        all_emb = torch.cat([self.user_embedding.weight, initial_items], dim=0)
        layer_embeddings = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            layer_embeddings.append(all_emb)
        final = torch.stack(layer_embeddings, dim=1).mean(dim=1)
        return final[:self.n_users], final[self.n_users:]


def load_best_model(device, content_embeddings, has_content):
    if not BEST_CHECKPOINT.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {BEST_CHECKPOINT}")
    checkpoint = safe_torch_load(BEST_CHECKPOINT, device)
    cfg = checkpoint.get("config", {})

    expected = {
        "model": "Content-Enhanced LightGCN",
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_dimension": CONTENT_DIM,
        "embedding_dimension": EMBEDDING_DIM,
        "gcn_layers": N_LAYERS,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(
                f"Checkpoint config mismatch: {key}={cfg.get(key)!r}, expected {value!r}"
            )

    model = ContentEnhancedLightGCN(
        N_USERS, N_ITEMS, CONTENT_DIM, EMBEDDING_DIM, N_LAYERS,
        content_embeddings, has_content.astype(np.float32),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    print("\n========== CHECKPOINT VALIDATION ==========")
    print("Checkpoint:", BEST_CHECKPOINT)
    print("Best Epoch:", checkpoint["epoch"])
    print("Best Validation NDCG@20:", f"{checkpoint['best_ndcg20']:.9f}")
    print("Content Gate:", f"{model.content_gate().item():.6f}")
    print("Model weights loaded successfully.")
    return model, checkpoint


@torch.no_grad()
def evaluate(model, adjacency, truth, test_users, train_matrix, device):
    model.eval()
    print("\nComputing final user/item embeddings...")
    t0 = time.time()
    user_emb, item_emb = model.compute_embeddings(adjacency)
    if not torch.isfinite(user_emb).all() or not torch.isfinite(item_emb).all():
        raise ValueError("Non-finite final embeddings.")
    print("Embedding computation time:", f"{time.time() - t0:.2f}s")

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    max_k = max(TOP_K)

    for start in range(0, len(test_users), EVAL_BATCH_SIZE):
        batch_users = test_users[start:start + EVAL_BATCH_SIZE]
        users_t = torch.as_tensor(batch_users, dtype=torch.long, device=device)
        scores = (user_emb[users_t] @ item_emb.T).clone()

        # Exclude only interactions observed in the Standard training set.
        for row, user in enumerate(batch_users):
            lo, hi = train_matrix.indptr[user], train_matrix.indptr[user + 1]
            seen = train_matrix.indices[lo:hi]
            if len(seen):
                scores[row, seen] = -torch.inf

        top_items = torch.topk(scores, k=max_k, dim=1).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            targets = truth[int(user)]
            ranked = top_items[row].tolist()
            for k in TOP_K:
                hits = [1 if item in targets else 0 for item in ranked[:k]]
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

        done = min(start + EVAL_BATCH_SIZE, len(test_users))
        print(f"\rEvaluated {done:,}/{len(test_users):,} users", end="", flush=True)

    print()
    results = {
        "model": "Content-Enhanced LightGCN",
        "checkpoint": str(BEST_CHECKPOINT),
        "best_epoch": int(checkpoint_epoch),
        "best_validation_ndcg20": float(checkpoint_ndcg),
        "users_evaluated": int(len(test_users)),
        "test_interactions": int(sum(len(truth[int(u)]) for u in test_users)),
        "evaluation": "Full ranking over all 10050 items",
        "masking": "Standard training interactions excluded",
        "content_eligible_items": int(content_count),
        "items_without_content": int(N_ITEMS - content_count),
        "content_gate": float(model.content_gate().item()),
    }
    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))
    return results


checkpoint_epoch = None
checkpoint_ndcg = None
content_count = None


def main():
    global checkpoint_epoch, checkpoint_ndcg, content_count

    start_time = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device()

    print_section("LOADING STANDARD TRAIN / TEST")
    train = load_interactions(TRAIN_FILE, "Standard training")
    test = load_interactions(TEST_FILE, "Standard test")
    check_train_test_disjoint(train, test)
    print("Training interactions:", f"{len(train):,}")
    print("Test interactions:", f"{len(test):,}")
    print("Training users:", f"{train.user_idx.nunique():,}")
    print("Training items:", f"{train.item_idx.nunique():,}")

    print_section("LOADING CONTENT EMBEDDINGS")
    content_embeddings, has_content, content_cfg = load_content()
    content_count = int(has_content.sum())
    print("Content embedding shape:", content_embeddings.shape)
    print("Content-eligible games:", f"{content_count:,}")
    print("Games without content:", f"{N_ITEMS - content_count:,}")

    print_section("LOADING STANDARD GRAPH")
    adjacency = load_graph(device)

    train_matrix = build_train_matrix(train)
    truth, test_users = prepare_ground_truth(test)
    print("Test users:", f"{len(test_users):,}")

    print_section("LOADING BEST CHECKPOINT")
    model, checkpoint = load_best_model(
        device, content_embeddings, has_content
    )
    checkpoint_epoch = int(checkpoint["epoch"])
    checkpoint_ndcg = float(checkpoint["best_ndcg20"])

    print_section("RUNNING FULL-RANKING TEST")
    results = evaluate(
        model, adjacency, truth, test_users, train_matrix, device
    )

    results["content_embedding_model"] = content_cfg.get("model_name")
    results["runtime_seconds"] = float(time.time() - start_time)

    if TRAIN_SUMMARY_FILE.exists():
        with open(TRAIN_SUMMARY_FILE, encoding="utf-8") as f:
            train_summary = json.load(f)
        results["training_summary_best_epoch"] = train_summary.get("best_epoch")
        results["training_summary_best_validation_ndcg20"] = (
            train_summary.get("best_validation_ndcg20")
        )

    atomic_json_save(results, RESULT_DIR / "test_results.json")

    comparison = {
        "model": "Content-Enhanced LightGCN",
        "test": results,
        "validation": None,
    }
    if VALIDATION_FILE.exists():
        with open(VALIDATION_FILE, encoding="utf-8") as f:
            comparison["validation"] = json.load(f)
    atomic_json_save(comparison, RESULT_DIR / "test_summary.json")

    print_section("FINAL CONTENT-ENHANCED LIGHTGCN TEST RESULTS")
    print(json.dumps(results, indent=4, ensure_ascii=False))
    print_section("TEST EVALUATION COMPLETED")
    print("Saved:", RESULT_DIR / "test_results.json")
    print("Saved:", RESULT_DIR / "test_summary.json")
    print("Total runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
