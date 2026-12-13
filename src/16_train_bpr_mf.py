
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

BATCH_SIZE = 4096

LEARNING_RATE = 0.001

EPOCHS = 60

REG_WEIGHT = 1e-4

PATIENCE = 5

EVAL_BATCH_SIZE = 128

TOP_K = [10, 20]

TRAIN_FILE = "data/splits/standard/train.csv"

VALIDATION_FILE = "data/splits/standard/validation.csv"

OUTPUT_DIR = Path("experiments/results/bpr_mf")

CHECKPOINT_FILE = OUTPUT_DIR / "best_model.pt"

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

        print("CUDA available:", torch.cuda.get_device_name(0))

    else:

        device = torch.device("cpu")

        print("CUDA unavailable. Using CPU.")

    return device


# ============================================================
# 3. BPR-MF Model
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

        nn.init.normal_(
            self.user_embedding.weight,
            std=0.01
        )

        nn.init.normal_(
            self.item_embedding.weight,
            std=0.01
        )

    def forward(self, users, pos_items, neg_items):

        user_emb = self.user_embedding(users)

        pos_emb = self.item_embedding(pos_items)

        neg_emb = self.item_embedding(neg_items)

        pos_scores = (
            user_emb * pos_emb
        ).sum(dim=1)

        neg_scores = (
            user_emb * neg_emb
        ).sum(dim=1)

        return (
            pos_scores,
            neg_scores,
            user_emb,
            pos_emb,
            neg_emb
        )

    def predict(self, users, items=None):

        user_emb = self.user_embedding(users)

        if items is None:

            item_emb = self.item_embedding.weight

        else:

            item_emb = self.item_embedding(items)

        return user_emb @ item_emb.T


# ============================================================
# 4. Load Training and Validation Data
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

    if train.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError("Duplicate training pairs detected.")

    if train["user_idx"].max() >= N_USERS:
        raise ValueError("User index out of bounds.")

    if train["item_idx"].max() >= N_ITEMS:
        raise ValueError("Item index out of bounds.")

    print("\n========== DATA SUMMARY ==========")

    print(f"Train interactions: {len(train):,}")

    print(f"Validation interactions: {len(validation):,}")

    print(f"Train users: {train['user_idx'].nunique():,}")

    print(f"Train items: {train['item_idx'].nunique():,}")

    return train, validation


# ============================================================
# 5. Build Sparse User-Item Matrix
# ============================================================

def build_train_matrix(train):

    print("\nBuilding training interaction matrix...")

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

    matrix.eliminate_zeros()

    if matrix.nnz != len(train):

        raise ValueError(
            "Training matrix contains unexpected duplicates."
        )

    print("Matrix shape:", matrix.shape)

    print("Matrix nonzero entries:", matrix.nnz)

    return matrix


# ============================================================
# 6. Negative Sampling
# ============================================================


def sample_negative_items(
    users,
    positive_keys,
    rng
):
    """
    Uniformly sample items that the user has NOT
    interacted with in the training set.

    Positive pairs are encoded as:
        key = user_idx * N_ITEMS + item_idx

    Binary search is used to check whether a sampled
    user-item pair exists in the training set.

    Validation/Test labels are not used.
    """

    users = np.asarray(users, dtype=np.int64)

    # Initial uniform negative sampling.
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

    # Resample only candidates that are positive interactions.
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
# 7. BPR Loss
# ============================================================

def bpr_loss(
    pos_scores,
    neg_scores,
    user_emb,
    pos_emb,
    neg_emb
):

    ranking_loss = -F.logsigmoid(
        pos_scores - neg_scores
    ).mean()

    regularization = (
        user_emb.pow(2).sum(dim=1) +
        pos_emb.pow(2).sum(dim=1) +
        neg_emb.pow(2).sum(dim=1)
    ).mean()

    return (
        ranking_loss +
        REG_WEIGHT * regularization
    )


# ============================================================
# 8. Full Ranking Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    evaluation_df,
    train_matrix,
    device
):

    model.eval()

    print("Running full-ranking evaluation...")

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

    item_emb = model.item_embedding.weight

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

        user_emb = model.user_embedding(users_tensor)

        scores = user_emb @ item_emb.T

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

                ndcg = dcg / idcg if idcg > 0 else 0.0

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
# 9. Training Loop
# ============================================================

def train_model():

    set_seed(SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    device = get_device()

    train, validation = load_data()

    train_matrix = build_train_matrix(train)

    model = BPRMF(
        N_USERS,
        N_ITEMS,
        EMBEDDING_DIM
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_users = train["user_idx"].to_numpy(
        dtype=np.int64
    )

    train_items = train["item_idx"].to_numpy(
        dtype=np.int64
    )

    rng = np.random.default_rng(SEED)

    # Encode all observed training user-item pairs.
    # This allows efficient negative sampling using binary search.

    positive_keys = np.sort(
        train_users * N_ITEMS + train_items
    )

    print(
        f"Positive pair keys prepared: "
        f"{len(positive_keys):,}"
    )

    history = []

    best_ndcg = -1.0

    best_epoch = 0

    patience_counter = 0

    best_validation = None

    print("\n========== TRAINING CONFIGURATION ==========")

    config = {

        "model": "BPR-MF",

        "seed": SEED,

        "num_users": N_USERS,

        "num_items": N_ITEMS,

        "embedding_dim": EMBEDDING_DIM,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "epochs": EPOCHS,

        "regularization": REG_WEIGHT,

        "optimizer": "Adam",

        "loss": "BPR",

        "negative_sampling": "Uniform over train-unobserved items",

        "early_stopping_patience": PATIENCE,

        "evaluation": "Full ranking",

        "top_k": TOP_K,

        "device": str(device)
    }

    print(json.dumps(
        config,
        indent=4,
        ensure_ascii=False
    ))

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Epoch Training
    # --------------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

        model.train()

        start_time = time.time()

        permutation = rng.permutation(
            len(train_users)
        )

        epoch_loss = 0.0

        batch_count = 0

        for start in range(
            0,
            len(permutation),
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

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

            optimizer.zero_grad(set_to_none=True)

            (
                pos_scores,
                neg_scores,
                user_emb,
                pos_emb,
                neg_emb
            ) = model(
                users_tensor,
                pos_tensor,
                neg_tensor
            )

            loss = bpr_loss(
                pos_scores,
                neg_scores,
                user_emb,
                pos_emb,
                neg_emb
            )

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

            batch_count += 1

        average_loss = epoch_loss / batch_count

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        validation_metrics = evaluate(
            model,
            validation,
            train_matrix,
            device
        )

        elapsed = time.time() - start_time

        print("\n" + "=" * 55)

        print(f"Epoch {epoch}/{EPOCHS}")

        print(f"Training Loss: {average_loss:.6f}")

        for key, value in validation_metrics.items():

            if key == "users_evaluated":
                print(f"{key}: {value:,}")

            else:
                print(f"{key}: {value:.6f}")

        print(f"Epoch Time: {elapsed:.2f}s")

        record = {
            "epoch": epoch,
            "train_loss": average_loss,
            "epoch_time": elapsed,
            **validation_metrics
        }

        history.append(record)

        # ----------------------------------------------------
        # Save Best Checkpoint
        # ----------------------------------------------------

        current_ndcg = validation_metrics["NDCG@20"]

        if current_ndcg > best_ndcg:

            best_ndcg = current_ndcg

            best_epoch = epoch

            patience_counter = 0

            best_validation = validation_metrics

            torch.save(
                {
                    "model_state_dict": model.state_dict(),

                    "config": config,

                    "best_epoch": best_epoch,

                    "best_validation": best_validation,

                    "best_ndcg20": best_ndcg
                },
                CHECKPOINT_FILE
            )

            print(
                f"New best model saved. "
                f"Validation NDCG@20: {best_ndcg:.6f}"
            )

        else:

            patience_counter += 1

            print(
                f"No improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # Save training history after every epoch.
        pd.DataFrame(history).to_csv(
            HISTORY_FILE,
            index=False
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # Final Summary
    # --------------------------------------------------------

    print("\n========== TRAINING COMPLETED ==========")

    print(f"Best epoch: {best_epoch}")

    print(f"Best Validation NDCG@20: {best_ndcg:.6f}")

    print(f"Checkpoint: {CHECKPOINT_FILE}")

    print(f"History: {HISTORY_FILE}")


# ============================================================
# 10. Main
# ============================================================

if __name__ == "__main__":

    train_model()
