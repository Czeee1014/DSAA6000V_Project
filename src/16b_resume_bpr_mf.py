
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
REG_WEIGHT = 1e-4

START_EPOCH = 61
MAX_EPOCHS = 100

PATIENCE = 10
MIN_DELTA = 1e-4

EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]

TRAIN_FILE = "data/splits/standard/train.csv"
VALIDATION_FILE = "data/splits/standard/validation.csv"

OUTPUT_DIR = Path("experiments/results/bpr_mf")

INITIAL_CHECKPOINT = OUTPUT_DIR / "best_model_60ep.pt"
BEST_CHECKPOINT = OUTPUT_DIR / "best_model.pt"
LAST_CHECKPOINT = OUTPUT_DIR / "last_checkpoint.pt"

HISTORY_FILE = OUTPUT_DIR / "training_history.csv"
CONFIG_FILE = OUTPUT_DIR / "resume_config.json"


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

        print(
            "CUDA available:",
            torch.cuda.get_device_name(0)
        )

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


# ============================================================
# 4. Load Data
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

    print("\n========== DATA SUMMARY ==========")

    print(f"Train interactions: {len(train):,}")

    print(f"Validation interactions: {len(validation):,}")

    print(f"Train users: {train['user_idx'].nunique():,}")

    print(f"Train items: {train['item_idx'].nunique():,}")

    return train, validation


# ============================================================
# 5. Build Training Matrix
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
            "Unexpected duplicate interactions."
        )

    return matrix


# ============================================================
# 6. Negative Sampling
# ============================================================

def sample_negative_items(
    users,
    positive_keys,
    rng
):

    users = np.asarray(
        users,
        dtype=np.int64
    )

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

    ground_truth = {}

    for user, group in evaluation_df.groupby("user_idx"):

        ground_truth[int(user)] = set(
            group["item_idx"].astype(int).tolist()
        )

    eval_users = np.array(
        sorted(ground_truth.keys()),
        dtype=np.int64
    )

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}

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

                ndcg = (
                    dcg / idcg
                    if idcg > 0 else 0.0
                )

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
# 9. Save Last Checkpoint
# ============================================================

def save_last_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    best_epoch,
    best_ndcg,
    best_validation,
    config,
    rng
):

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "epoch": epoch,

        "best_epoch": best_epoch,

        "best_ndcg20": best_ndcg,

        "best_validation": best_validation,

        "config": config,

        "numpy_rng_state": rng.bit_generator.state,

        "torch_rng_state": torch.get_rng_state(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        )
    }

    torch.save(
        checkpoint,
        LAST_CHECKPOINT
    )


# ============================================================
# 10. Resume Training
# ============================================================

def resume_training():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INITIAL_CHECKPOINT.exists():

        raise FileNotFoundError(
            f"Missing initial checkpoint: {INITIAL_CHECKPOINT}"
        )

    if not HISTORY_FILE.exists():

        raise FileNotFoundError(
            f"Missing training history: {HISTORY_FILE}"
        )

    device = get_device()

    # --------------------------------------------------------
    # Load existing Epoch 60 results
    # --------------------------------------------------------

    print("\nLoading Epoch 60 checkpoint...")

    checkpoint = torch.load(
        INITIAL_CHECKPOINT,
        map_location=device,
        weights_only=False
    )

    old_config = checkpoint["config"]

    if old_config["num_users"] != N_USERS:
        raise ValueError("User dimension mismatch.")

    if old_config["num_items"] != N_ITEMS:
        raise ValueError("Item dimension mismatch.")

    if old_config["embedding_dim"] != EMBEDDING_DIM:
        raise ValueError("Embedding dimension mismatch.")

    best_epoch = int(checkpoint["best_epoch"])

    best_ndcg = float(checkpoint["best_ndcg20"])

    best_validation = checkpoint["best_validation"]

    print(f"Loaded best epoch: {best_epoch}")

    print(f"Loaded best NDCG@20: {best_ndcg:.6f}")

    if best_epoch != 60:

        raise ValueError(
            "This script expects the Epoch 60 checkpoint."
        )

    # --------------------------------------------------------
    # Load existing training history
    # --------------------------------------------------------

    history_df = pd.read_csv(HISTORY_FILE)

    if history_df["epoch"].max() != 60:

        raise ValueError(
            "Expected existing training history to end at Epoch 60."
        )

    if len(history_df) != 60:

        raise ValueError(
            "Unexpected training history length."
        )

    history = history_df.to_dict("records")

    print("Existing history loaded: 60 epochs")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    train, validation = load_data()

    train_matrix = build_train_matrix(train)

    train_users = train["user_idx"].to_numpy(
        dtype=np.int64
    )

    train_items = train["item_idx"].to_numpy(
        dtype=np.int64
    )

    positive_keys = np.sort(
        train_users * N_ITEMS + train_items
    )

    print(
        f"\nPositive pair keys prepared: "
        f"{len(positive_keys):,}"
    )

    # --------------------------------------------------------
    # Restore model weights
    # --------------------------------------------------------

    model = BPRMF(
        N_USERS,
        N_ITEMS,
        EMBEDDING_DIM
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\nModel weights restored successfully.")

    # Important:
    # The old checkpoint did not contain Adam optimizer state.
    # Therefore, a new Adam optimizer is initialized.

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        threshold=MIN_DELTA,
        min_lr=1e-5
    )

    # Use a new deterministic random stream for continuation.
    rng = np.random.default_rng(SEED + 60)

    set_seed(SEED + 60)

    print("\n========== RESUME CONFIGURATION ==========")

    config = {

        "model": "BPR-MF",
        "num_users": N_USERS,
        "num_items": N_ITEMS,

        "seed": SEED,

        "resume_from_epoch": 60,

        "start_epoch": START_EPOCH,

        "maximum_total_epochs": MAX_EPOCHS,

        "embedding_dim": EMBEDDING_DIM,

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "regularization": REG_WEIGHT,

        "optimizer": "Adam",

        "optimizer_state_restored": False,

        "optimizer_state": "Reinitialized",

        "loss": "BPR",

        "negative_sampling": "Uniform over train-unobserved items",

        "early_stopping_patience": PATIENCE,

        "minimum_improvement": MIN_DELTA,

        "scheduler": "ReduceLROnPlateau",

        "scheduler_factor": 0.5,

        "scheduler_patience": 3,

        "evaluation": "Full ranking",

        "top_k": TOP_K,

        "device": str(device)
    }

    print(json.dumps(
        config,
        indent=4,
        ensure_ascii=False
    ))

    with open(
        CONFIG_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # Resume training from Epoch 61
    # --------------------------------------------------------

    patience_counter = 0

    print("\n========== RESUMED TRAINING ==========")

    print("Starting from Epoch 61.")

    print(f"Maximum total epochs: {MAX_EPOCHS}")

    print(f"Initial best NDCG@20: {best_ndcg:.6f}")

    for epoch in range(
        START_EPOCH,
        MAX_EPOCHS + 1
    ):

        model.train()

        start_time = time.time()

        permutation = rng.permutation(
            len(train_users)
        )

        epoch_loss = 0.0

        batch_count = 0

        # ----------------------------------------------------
        # Training batches
        # ----------------------------------------------------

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

        current_ndcg = validation_metrics["NDCG@20"]

        # Update learning rate based on validation performance.
        scheduler.step(current_ndcg)

        current_lr = optimizer.param_groups[0]["lr"]

        elapsed = time.time() - start_time

        print("\n" + "=" * 55)

        print(f"Epoch {epoch}/{MAX_EPOCHS}")

        print(f"Training Loss: {average_loss:.6f}")

        for key, value in validation_metrics.items():

            if key == "users_evaluated":

                print(f"{key}: {value:,}")

            else:

                print(f"{key}: {value:.6f}")

        print(f"Learning Rate: {current_lr:.7f}")

        print(f"Epoch Time: {elapsed:.2f}s")

        record = {

            "epoch": epoch,

            "train_loss": average_loss,

            "epoch_time": elapsed,

            "learning_rate": current_lr,

            **validation_metrics
        }

        history.append(record)

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        if current_ndcg > best_ndcg + MIN_DELTA:

            best_ndcg = current_ndcg

            best_epoch = epoch

            best_validation = validation_metrics

            patience_counter = 0

            torch.save(
                {

                    "model_state_dict": model.state_dict(),

                    "optimizer_state_dict": optimizer.state_dict(),

                    "scheduler_state_dict": scheduler.state_dict(),

                    "config": config,

                    "best_epoch": best_epoch,

                    "best_validation": best_validation,

                    "best_ndcg20": best_ndcg
                },
                BEST_CHECKPOINT
            )

            print(
                f"New best model saved. "
                f"NDCG@20: {best_ndcg:.6f}"
            )

        else:

            patience_counter += 1

            print(
                f"No significant improvement: "
                f"{patience_counter}/{PATIENCE}"
            )

        # ----------------------------------------------------
        # Save history after every epoch
        # ----------------------------------------------------

        pd.DataFrame(history).to_csv(
            HISTORY_FILE,
            index=False
        )

        # ----------------------------------------------------
        # Save last checkpoint after every epoch
        # --------------------------------------------------------

        save_last_checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            config,
            rng
        )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if patience_counter >= PATIENCE:

            print("\nEarly stopping triggered.")

            break

    # --------------------------------------------------------
    # Final Summary
    # --------------------------------------------------------

    print("\n========== RESUME TRAINING COMPLETED ==========")

    print(f"Last epoch: {epoch}")

    print(f"Best epoch: {best_epoch}")

    print(f"Best Validation NDCG@20: {best_ndcg:.6f}")

    print(f"Best checkpoint: {BEST_CHECKPOINT}")

    print(f"Last checkpoint: {LAST_CHECKPOINT}")

    print(f"Training history: {HISTORY_FILE}")

    print("\nPrevious 60 Epochs were NOT repeated.")


# ============================================================
# 11. Main
# ============================================================

if __name__ == "__main__":

    resume_training()
