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

EMBEDDING_DIM = 64
EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]

SPLITS = ["S80", "S60", "S40", "S20", "S10"]

SPLIT_ROOT = Path("data/splits/sparsity")
RESULT_ROOT = Path("experiments/results/bpr_mf_sparsity")


# ============================================================
# 2. Model
# ============================================================

class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim):
        super().__init__()
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)


# ============================================================
# 3. Utilities
# ============================================================

def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Using CPU.")
    return device


def load_interactions(path, name):
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32}
    )

    if df.empty:
        raise ValueError(f"{name} is empty: {path}")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate pairs in {name}.")

    return df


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


def prepare_ground_truth(test):
    ground_truth = {}

    for user, group in test.groupby("user_idx", sort=False):
        ground_truth[int(user)] = set(
            group["item_idx"].astype(int).tolist()
        )

    users = np.array(sorted(ground_truth), dtype=np.int64)
    return ground_truth, users


# ============================================================
# 4. Load checkpoint
# ============================================================

def load_model(checkpoint_path, device):
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    state = checkpoint["model_state_dict"]

    user_shape = state["user_embedding.weight"].shape
    item_shape = state["item_embedding.weight"].shape

    if user_shape != (N_USERS, EMBEDDING_DIM):
        raise ValueError(f"Unexpected user embedding shape: {user_shape}")

    if item_shape != (N_ITEMS, EMBEDDING_DIM):
        raise ValueError(f"Unexpected item embedding shape: {item_shape}")

    model = BPRMF(
        N_USERS, N_ITEMS, EMBEDDING_DIM
    ).to(device)

    model.load_state_dict(state)
    model.eval()

    return model, checkpoint


# ============================================================
# 5. Full ranking evaluation
# ============================================================

@torch.no_grad()
def evaluate(model, test, train_matrix, device):
    ground_truth, eval_users = prepare_ground_truth(test)

    user_emb = model.user_embedding.weight
    item_emb = model.item_embedding.weight

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}

    max_k = max(TOP_K)

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]

        users_tensor = torch.as_tensor(
            batch_users, dtype=torch.long, device=device
        )

        scores = user_emb[users_tensor] @ item_emb.T
        scores = scores.clone()

        # Mask only the interactions in this sparsity split's training set.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen_items = train_matrix.indices[lo:hi]

            if len(seen_items):
                scores[row, seen_items] = -torch.inf

        top_items = torch.topk(
            scores, k=max_k, dim=1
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

                ideal_len = min(len(truth), k)
                idcg = sum(
                    1 / np.log2(rank + 2)
                    for rank in range(ideal_len)
                )

                ndcg = dcg / idcg if idcg > 0 else 0.0

                recalls[k].append(recall)
                ndcgs[k].append(ndcg)

    results = {
        "users_evaluated": len(eval_users),
        "test_interactions": len(test),
        "evaluation": "Full ranking over all 10050 items",
        "masking": "Only this split's training interactions excluded"
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 6. Main
# ============================================================

def main():
    device = get_device()

    test_path = SPLIT_ROOT / "test.csv"
    test = load_interactions(test_path, "Shared Test")

    all_results = []

    for split in SPLITS:
        print("\n" + "=" * 70)
        print("Evaluating BPR-MF:", split)

        train_path = SPLIT_ROOT / split / "train.csv"
        train = load_interactions(train_path, f"{split} Training")

        train_matrix = build_train_matrix(train)

        checkpoint_path = (
            RESULT_ROOT / split / "best_model.pt"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for {split}: {checkpoint_path}"
            )

        model, checkpoint = load_model(
            checkpoint_path, device
        )

        metrics = evaluate(
            model,
            test,
            train_matrix,
            device
        )

        metrics.update({
            "model": "BPR-MF",
            "split": split,
            "train_interactions": len(train),
            "best_epoch": int(checkpoint["best_epoch"]),
            "best_validation_ndcg20": float(
                checkpoint["best_ndcg20"]
            )
        })

        print("\n========== TEST RESULTS:", split, "==========")
        print(json.dumps(metrics, indent=4, ensure_ascii=False))

        split_dir = RESULT_ROOT / split
        split_dir.mkdir(parents=True, exist_ok=True)

        with open(
            split_dir / "test_results.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                metrics,
                f,
                indent=4,
                ensure_ascii=False
            )

        all_results.append(metrics)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Include the existing S100 Standard BPR-MF test result.
    s100_path = Path("experiments/results/bpr_mf/test_results.json")

    if s100_path.exists():
        with open(s100_path, "r", encoding="utf-8") as f:
            s100 = json.load(f)

        s100_row = {
            "model": "BPR-MF",
            "split": "S100",
            "train_interactions": 2590328,
            "best_epoch": s100.get("best_epoch"),
            "Recall@10": s100["Recall@10"],
            "NDCG@10": s100["NDCG@10"],
            "Recall@20": s100["Recall@20"],
            "NDCG@20": s100["NDCG@20"],
            "best_validation_ndcg20": s100.get(
                "best_validation_ndcg20"
            )
        }

        all_results.append(s100_row)
    else:
        print(
            "WARNING: Existing S100 BPR-MF test_results.json not found; "
            "S100 will be omitted."
        )

    order = {
        "S100": 100,
        "S80": 80,
        "S60": 60,
        "S40": 40,
        "S20": 20,
        "S10": 10
    }

    result_df = pd.DataFrame(all_results)
    result_df["_order"] = result_df["split"].map(order)
    result_df = result_df.sort_values("_order").drop(columns="_order")

    RESULT_ROOT.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        RESULT_ROOT / "test_comparison.csv",
        index=False
    )

    with open(
        RESULT_ROOT / "test_comparison.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            result_df.to_dict(orient="records"),
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n========== BPR-MF SPARSITY TEST COMPARISON ==========")
    print(result_df.to_string(index=False))
    print("\nSaved:", RESULT_ROOT / "test_comparison.csv")


def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32}
    )

    if df.empty:
        raise ValueError(f"{name} is empty.")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate pairs in {name}.")

    if (
        df["user_idx"].min() < 0
        or df["user_idx"].max() >= N_USERS
        or df["item_idx"].min() < 0
        or df["item_idx"].max() >= N_ITEMS
    ):
        raise ValueError(f"Index out of range in {name}.")

    return df


if __name__ == "__main__":
    main()
