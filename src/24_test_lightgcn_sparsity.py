import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn

N_USERS = 68403
N_ITEMS = 10050
EMBEDDING_DIM = 64
N_LAYERS = 3
EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]
SPLITS = ["S80", "S60", "S40", "S20", "S10"]
SPLIT_ROOT = Path("data/splits/sparsity")
GRAPH_ROOT = Path("data/graphs/sparsity")
RESULT_ROOT = Path("experiments/results/lightgcn_sparsity_v2")


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim, n_layers):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

    def compute_embeddings(self, adjacency):
        all_emb = torch.cat(
            [self.user_embedding.weight, self.item_embedding.weight], dim=0
        )
        layers = [all_emb]
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(adjacency, all_emb)
            layers.append(all_emb)
        final = torch.stack(layers, dim=1).mean(dim=1)
        return final[:self.n_users], final[self.n_users:]


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Using CPU.")
    return device


def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32},
    )
    if df.empty:
        raise ValueError(f"{name} is empty")
    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate pairs in {name}")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"User index out of range in {name}")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"Item index out of range in {name}")
    return df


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
        raise ValueError("Training matrix nnz mismatch")
    return matrix


def load_graph(split, device):
    path = GRAPH_ROOT / split / "normalized_adjacency.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    adj = sp.load_npz(path).tocoo().astype(np.float32)
    expected = (N_USERS + N_ITEMS, N_USERS + N_ITEMS)
    if adj.shape != expected:
        raise ValueError(f"{split} graph shape mismatch: {adj.shape}")
    if (adj - adj.T).nnz != 0:
        raise ValueError(f"{split} graph is not symmetric")
    indices = np.vstack([adj.row, adj.col]).astype(np.int64)
    values = adj.data.astype(np.float32, copy=False)
    return torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(values),
        size=expected,
        dtype=torch.float32,
        device=device,
    ).coalesce()


def prepare_ground_truth(test):
    truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in test.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(truth), dtype=np.int64)
    return truth, users


def load_model(checkpoint_path, device):
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint.get("config", {})
    if config.get("model") != "LightGCN":
        raise ValueError("Checkpoint is not a LightGCN checkpoint")
    if config.get("num_users") != N_USERS or config.get("num_items") != N_ITEMS:
        raise ValueError("Checkpoint user/item dimensions do not match")
    if config.get("embedding_dim") != EMBEDDING_DIM:
        raise ValueError("Checkpoint embedding dimension mismatch")
    if config.get("n_layers") != N_LAYERS:
        raise ValueError("Checkpoint GCN layer count mismatch")

    model = LightGCN(N_USERS, N_ITEMS, EMBEDDING_DIM, N_LAYERS).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def evaluate(model, adjacency, test, train_matrix, device):
    truth, eval_users = prepare_ground_truth(test)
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

        # Mask only the current split's training interactions.
        for row, user in enumerate(batch_users):
            lo, hi = train_matrix.indptr[user], train_matrix.indptr[user + 1]
            seen = train_matrix.indices[lo:hi]
            if len(seen):
                scores[row, seen] = -torch.inf

        top_items = torch.topk(scores, k=max_k, dim=1).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            user_truth = truth[int(user)]
            ranked = top_items[row].tolist()
            for k in TOP_K:
                hits = [1 if item in user_truth else 0 for item in ranked[:k]]
                recalls[k].append(sum(hits) / len(user_truth))
                dcg = sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                )
                ideal_len = min(len(user_truth), k)
                idcg = sum(
                    1 / np.log2(rank + 2)
                    for rank in range(ideal_len)
                )
                ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)

    result = {
        "users_evaluated": len(eval_users),
        "test_interactions": len(test),
        "evaluation": "Full ranking over all 10050 items",
        "masking": "Only this split's training interactions excluded",
    }
    for k in TOP_K:
        result[f"Recall@{k}"] = float(np.mean(recalls[k]))
        result[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))
    return result


def main():
    device = get_device()
    test = load_interactions(SPLIT_ROOT / "test.csv", "Shared test")
    all_results = []

    for split in SPLITS:
        print("\n" + "=" * 70)
        print("Evaluating LightGCN:", split)

        train = load_interactions(
            SPLIT_ROOT / split / "train.csv", f"{split} training"
        )
        train_matrix = build_train_matrix(train)
        adjacency = load_graph(split, device)

        checkpoint_path = RESULT_ROOT / split / "best_model.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing {split} best checkpoint: {checkpoint_path}"
            )

        model, checkpoint = load_model(checkpoint_path, device)
        metrics = evaluate(model, adjacency, test, train_matrix, device)

        metrics.update({
            "model": "LightGCN",
            "split": split,
            "train_interactions": len(train),
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_ndcg20": float(checkpoint["best_ndcg20"]),
        })

        print("\n========== TEST RESULTS:", split, "==========")
        print(json.dumps(metrics, indent=4, ensure_ascii=False))

        split_dir = RESULT_ROOT / split
        split_dir.mkdir(parents=True, exist_ok=True)
        with open(split_dir / "test_results.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=4, ensure_ascii=False)

        all_results.append(metrics)
        del model, adjacency
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Include existing Standard S100 LightGCN test result.
    s100_path = Path(
        "experiments/results/lightgcn_accumulation/LG_A4_extended/test_results.json"
    )
    if not s100_path.exists():
        raise FileNotFoundError(
            "Existing S100 LightGCN test result not found: "
            f"{s100_path}"
        )

    with open(s100_path, "r", encoding="utf-8") as f:
        s100 = json.load(f)

    all_results.append({
        "model": "LightGCN",
        "split": "S100",
        "train_interactions": 2590328,
        "best_epoch": s100.get("best_epoch"),
        "best_validation_ndcg20": s100.get("best_validation_ndcg20"),
        "users_evaluated": s100.get("users_evaluated"),
        "test_interactions": s100.get("test_interactions"),
        "evaluation": s100.get("evaluation"),
        "masking": s100.get("masking"),
        "Recall@10": s100["Recall@10"],
        "NDCG@10": s100["NDCG@10"],
        "Recall@20": s100["Recall@20"],
        "NDCG@20": s100["NDCG@20"],
    })

    order = {"S100": 100, "S80": 80, "S60": 60, "S40": 40, "S20": 20, "S10": 10}
    df = pd.DataFrame(all_results)
    df["_order"] = df["split"].map(order)
    df = df.sort_values("_order").drop(columns="_order")

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULT_ROOT / "test_comparison.csv", index=False)
    with open(RESULT_ROOT / "test_comparison.json", "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, indent=4, ensure_ascii=False)

    print("\n========== LIGHTGCN SPARSITY TEST COMPARISON ==========")
    print(df.to_string(index=False))
    print("\nSaved:", RESULT_ROOT / "test_comparison.csv")


if __name__ == "__main__":
    main()
