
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

TEST_FILE = "data/splits/standard/test.csv"

TRAIN_FILE = "data/splits/standard/train.csv"

CHECKPOINT_FILE = (
    "experiments/results/bpr_mf/best_model.pt"
)

OUTPUT_FILE = (
    "experiments/results/bpr_mf/test_results.json"
)

EVAL_BATCH_SIZE = 128

TOP_K = [10, 20]


# ============================================================
# 2. Model Definition
# ============================================================

class BPRMF(nn.Module):

    def __init__(
        self,
        n_users,
        n_items,
        embedding_dim
    ):

        super().__init__()

        self.user_embedding = nn.Embedding(
            n_users,
            embedding_dim
        )

        self.item_embedding = nn.Embedding(
            n_items,
            embedding_dim
        )

    def predict(self, users):

        user_emb = self.user_embedding(users)

        item_emb = self.item_embedding.weight

        return user_emb @ item_emb.T


# ============================================================
# 3. Load Device and Data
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

    return train, test


# ============================================================
# 4. Build Training Matrix
# ============================================================

def build_train_matrix(train):

    return sp.csr_matrix(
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


# ============================================================
# 5. Load Best Checkpoint
# ============================================================


def load_model(device):

    print("\nLoading best BPR-MF checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location=device,
        weights_only=False
    )

    config = checkpoint["config"]

    state_dict = checkpoint["model_state_dict"]

    # --------------------------------------------------------
    # 1. Infer actual model dimensions from saved weights
    # --------------------------------------------------------

    user_weight = state_dict["user_embedding.weight"]

    item_weight = state_dict["item_embedding.weight"]

    checkpoint_n_users = user_weight.shape[0]

    checkpoint_n_items = item_weight.shape[0]

    user_embedding_dim = user_weight.shape[1]

    item_embedding_dim = item_weight.shape[1]

    if user_embedding_dim != item_embedding_dim:
        raise ValueError("User/Item embedding dimensions mismatch.")

    embedding_dim = user_embedding_dim

    # --------------------------------------------------------
    # 2. Validate model dimensions
    # --------------------------------------------------------

    if checkpoint_n_users != N_USERS:

        raise ValueError(
            f"User dimension mismatch: "
            f"{checkpoint_n_users} != {N_USERS}"
        )

    if checkpoint_n_items != N_ITEMS:

        raise ValueError(
            f"Item dimension mismatch: "
            f"{checkpoint_n_items} != {N_ITEMS}"
        )

    if config.get("embedding_dim", embedding_dim) != embedding_dim:

        raise ValueError(
            "Embedding dimension does not match checkpoint weights."
        )

    # --------------------------------------------------------
    # 3. Reconstruct model
    # --------------------------------------------------------

    model = BPRMF(
        N_USERS,
        N_ITEMS,
        embedding_dim
    )

    model.load_state_dict(state_dict)

    model = model.to(device)

    model.eval()

    # --------------------------------------------------------
    # 4. Print checkpoint information
    # --------------------------------------------------------

    print("\n========== CHECKPOINT VALIDATION ==========")

    print(f"Users: {checkpoint_n_users:,}")

    print(f"Items: {checkpoint_n_items:,}")

    print(f"Embedding Dimension: {embedding_dim}")

    print(f"Best Epoch: {checkpoint['best_epoch']}")

    print(
        f"Best Validation NDCG@20: "
        f"{checkpoint['best_ndcg20']:.6f}"
    )

    print("Model weights loaded successfully.")

    return model, checkpoint


# ============================================================
# 6. Full Ranking Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    test,
    train_matrix,
    device
):

    print("\nRunning final full-ranking evaluation...")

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

    item_emb = model.item_embedding.weight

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

        user_emb = model.user_embedding(users_tensor)

        scores = user_emb @ item_emb.T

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
                    if idcg > 0
                    else 0.0
                )

                recalls[k].append(recall)

                ndcgs[k].append(ndcg)

    results = {
        "users_evaluated": len(eval_users),
        "test_interactions": len(test),
        "evaluation": "Full ranking over all 10050 items",
        "masking": "Training interactions excluded"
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
# 7. Main
# ============================================================

if __name__ == "__main__":

    device = get_device()

    train, test = load_data()

    train_matrix = build_train_matrix(train)

    model, checkpoint = load_model(device)

    results = evaluate(
        model,
        test,
        train_matrix,
        device
    )

    results["model"] = "BPR-MF"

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
