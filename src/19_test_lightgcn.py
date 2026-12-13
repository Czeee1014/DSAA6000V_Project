
import json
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

TRAIN_FILE = "data/splits/standard/train.csv"
TEST_FILE = "data/splits/standard/test.csv"

GRAPH_FILE = (
    "data/graphs/standard/normalized_adjacency.npz"
)

CHECKPOINT_FILE = (
    "experiments/results/lightgcn_accumulation/LG_A4_extended/best_model.pt"
)

OUTPUT_FILE = (
    "experiments/results/lightgcn_accumulation/LG_A4_extended/test_results.json"
)

EVAL_BATCH_SIZE = 128

TOP_K = [10, 20]


# ============================================================
# 2. Device
# ============================================================

def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print(
            "Using GPU:",
            torch.cuda.get_device_name(0)
        )

    else:

        device = torch.device("cpu")

        print("Using CPU.")

    return device


# ============================================================
# 3. LightGCN Model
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

        final_emb = torch.stack(
            embeddings,
            dim=1
        ).mean(dim=1)

        final_user_emb = final_emb[:self.n_users]

        final_item_emb = final_emb[self.n_users:]

        return final_user_emb, final_item_emb


# ============================================================
# 4. Load Graph
# ============================================================

def load_graph(device):

    print("\nLoading normalized adjacency...")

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

    print("Graph shape:", adjacency.shape)

    print("Graph NNZ:", adjacency._nnz())

    return adjacency


# ============================================================
# 5. Load Data
# ============================================================

def load_data():

    print("\nLoading training interactions...")

    train = pd.read_csv(
        TRAIN_FILE,
        usecols=["user_idx", "item_idx"]
    )

    print("Loading test interactions...")

    test = pd.read_csv(
        TEST_FILE,
        usecols=["user_idx", "item_idx"]
    )

    if train.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError("Duplicate training pairs.")

    if test.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError("Duplicate test pairs.")

    print(f"Training interactions: {len(train):,}")

    print(f"Test interactions: {len(test):,}")

    return train, test


# ============================================================
# 6. Build Training Matrix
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

    return matrix


# ============================================================
# 7. Load Best Checkpoint
# ============================================================

def load_model(device):

    print("\nLoading best LightGCN checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["config"]

    state_dict = checkpoint["model_state_dict"]

    user_weight = state_dict[
        "user_embedding.weight"
    ]

    item_weight = state_dict[
        "item_embedding.weight"
    ]

    checkpoint_users = user_weight.shape[0]

    checkpoint_items = item_weight.shape[0]

    user_dim = user_weight.shape[1]

    item_dim = item_weight.shape[1]

    if checkpoint_users != N_USERS:

        raise ValueError("User dimension mismatch.")

    if checkpoint_items != N_ITEMS:

        raise ValueError("Item dimension mismatch.")

    if user_dim != item_dim:

        raise ValueError("Embedding dimensions mismatch.")

    embedding_dim = user_dim

    n_layers = config["n_layers"]

    if config["num_users"] != N_USERS:
        raise ValueError("Config user dimension mismatch.")

    if config["num_items"] != N_ITEMS:
        raise ValueError("Config item dimension mismatch.")

    if config["embedding_dim"] != embedding_dim:
        raise ValueError("Config embedding dimension mismatch.")

    model = LightGCN(
        N_USERS,
        N_ITEMS,
        embedding_dim,
        n_layers
    )

    model.load_state_dict(
        state_dict
    )

    model = model.to(device)

    model.eval()

    print("\n========== CHECKPOINT VALIDATION ==========")

    print(f"Users: {checkpoint_users:,}")

    print(f"Items: {checkpoint_items:,}")

    print(f"Embedding Dimension: {embedding_dim}")

    print(f"GCN Layers: {n_layers}")

    print(f"Best Epoch: {checkpoint['best_epoch']}")

    print(
        f"Best Validation NDCG@20: "
        f"{checkpoint['best_ndcg20']:.6f}"
    )

    print("Model weights loaded successfully.")

    return model, checkpoint


# ============================================================
# 8. Full Ranking Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    adjacency,
    test,
    train_matrix,
    device
):

    print("\nComputing final LightGCN embeddings...")

    model.eval()

    user_emb, item_emb = model.compute_embeddings(
        adjacency
    )

    ground_truth = {}

    for user, group in test.groupby("user_idx"):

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

    print("Running full-ranking evaluation...")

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

        # Exclude training interactions.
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

                ndcg = (
                    dcg / idcg
                    if idcg > 0 else 0.0
                )

                recalls[k].append(recall)

                ndcgs[k].append(ndcg)

    results = {

        "users_evaluated": len(eval_users),

        "test_interactions": len(test),

        "evaluation": (
            "Full ranking over all 10050 items"
        ),

        "masking": (
            "Training interactions excluded"
        )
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
# 9. Main
# ============================================================

if __name__ == "__main__":

    device = get_device()

    train, test = load_data()

    train_matrix = build_train_matrix(train)

    adjacency = load_graph(device)

    model, checkpoint = load_model(device)

    results = evaluate(
        model,
        adjacency,
        test,
        train_matrix,
        device
    )

    results["model"] = "LightGCN"

    results["best_epoch"] = int(
        checkpoint["best_epoch"]
    )

    results["best_validation_ndcg20"] = float(
        checkpoint["best_ndcg20"]
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(json.dumps(
        results,
        indent=4,
        ensure_ascii=False
    ))

    Path(OUTPUT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\n========== TEST COMPLETED ==========")
