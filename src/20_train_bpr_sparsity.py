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

MAX_EPOCHS = 100
PATIENCE = 10
MIN_DELTA = 1e-4

EVAL_BATCH_SIZE = 128
TOP_K = [10, 20]

SPLITS = ["S80", "S60", "S40", "S20", "S10"]

SPLIT_ROOT = Path("data/splits/sparsity")
OUTPUT_ROOT = Path("experiments/results/bpr_mf_sparsity")


# ============================================================
# 2. Reproducibility and device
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
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


# ============================================================
# 3. Data loading and validation
# ============================================================

def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32}
    )

    if df.empty:
        raise ValueError(f"{name} data is empty: {path}")

    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate pairs found in {name}: {path}")

    if df["user_idx"].min() < 0 or df["user_idx"].max() >= N_USERS:
        raise ValueError(f"{name}: user index out of range")

    if df["item_idx"].min() < 0 or df["item_idx"].max() >= N_ITEMS:
        raise ValueError(f"{name}: item index out of range")

    return df


def load_shared_evaluation_data():
    # The sparsity protocol stores one shared validation/test file
    # at the root, not separately inside each split directory.
    validation_path = SPLIT_ROOT / "validation.csv"
    test_path = SPLIT_ROOT / "test.csv"

    validation = load_interactions(validation_path, "Validation")
    test = load_interactions(test_path, "Test")

    return validation, test


def check_pair_disjointness(train, validation, test):
    train_keys = np.sort(
        train["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + train["item_idx"].to_numpy(dtype=np.int64)
    )

    val_keys = (
        validation["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + validation["item_idx"].to_numpy(dtype=np.int64)
    )

    test_keys = (
        test["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + test["item_idx"].to_numpy(dtype=np.int64)
    )

    def has_overlap(reference, candidates):
        pos = np.searchsorted(reference, candidates)
        valid = pos < len(reference)
        overlap = np.zeros(len(candidates), dtype=bool)
        overlap[valid] = reference[pos[valid]] == candidates[valid]
        return bool(overlap.any())

    if has_overlap(train_keys, val_keys):
        raise ValueError("Training-validation leakage detected.")

    if has_overlap(train_keys, test_keys):
        raise ValueError("Training-test leakage detected.")

    if has_overlap(np.sort(val_keys), test_keys):
        raise ValueError("Validation-test overlap detected.")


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
    matrix.eliminate_zeros()

    if matrix.nnz != len(train):
        raise ValueError("Training matrix contains duplicate pairs.")

    return matrix


# ============================================================
# 4. Model
# ============================================================

class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, embedding_dim):
        super().__init__()

        self.user_embedding = nn.Embedding(
            n_users, embedding_dim
        )
        self.item_embedding = nn.Embedding(
            n_items, embedding_dim
        )

        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

    def forward(self, users, pos_items, neg_items):
        user_emb = self.user_embedding(users)
        pos_emb = self.item_embedding(pos_items)
        neg_emb = self.item_embedding(neg_items)

        pos_scores = (user_emb * pos_emb).sum(dim=1)
        neg_scores = (user_emb * neg_emb).sum(dim=1)

        reg = (
            user_emb.pow(2).sum(dim=1)
            + pos_emb.pow(2).sum(dim=1)
            + neg_emb.pow(2).sum(dim=1)
        ).mean()

        return pos_scores, neg_scores, reg


# ============================================================
# 5. Negative sampling
# ============================================================

def sample_negative_items(users, positive_keys, rng):
    users = np.asarray(users, dtype=np.int64)

    negatives = rng.integers(
        0, N_ITEMS, size=len(users), dtype=np.int64
    )

    def invalid_mask(candidates):
        keys = users * N_ITEMS + candidates
        positions = np.searchsorted(positive_keys, keys)

        invalid = np.zeros(len(keys), dtype=bool)
        valid_positions = np.flatnonzero(positions < len(positive_keys))

        invalid[valid_positions] = (
            positive_keys[positions[valid_positions]]
            == keys[valid_positions]
        )
        return invalid

    invalid = invalid_mask(negatives)

    while invalid.any():
        count = int(invalid.sum())
        negatives[invalid] = rng.integers(
            0, N_ITEMS, size=count, dtype=np.int64
        )
        invalid = invalid_mask(negatives)

    return negatives


# ============================================================
# 6. Validation full ranking
# ============================================================

def prepare_ground_truth(df):
    ground_truth = {}
    for user, group in df.groupby("user_idx", sort=False):
        ground_truth[int(user)] = set(
            group["item_idx"].astype(int).tolist()
        )

    users = np.array(sorted(ground_truth), dtype=np.int64)
    return ground_truth, users


@torch.no_grad()
def evaluate(model, evaluation_df, ground_truth, eval_users,
             train_matrix, device):

    model.eval()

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

        # Exclude only this split's observed training interactions.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen = train_matrix.indices[lo:hi]

            if len(seen):
                scores[row, seen] = -torch.inf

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

    results = {"users_evaluated": len(eval_users)}

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 7. Checkpoint
# ============================================================

def save_checkpoint(path, model, optimizer, epoch, best_epoch,
                    best_ndcg, best_validation, config):
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "best_epoch": best_epoch,
        "best_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "config": config
    }
    atomic_torch_save(checkpoint, path)


# ============================================================
# 8. Train one sparsity split
# ============================================================

def train_split(split, validation, ground_truth, eval_users, device):

    print("\n" + "#" * 75)
    print(f"STARTING BPR-MF SPARSITY EXPERIMENT: {split}")
    print("#" * 75)

    set_seed(SEED)
    rng = np.random.default_rng(SEED)

    train_path = SPLIT_ROOT / split / "train.csv"
    train = load_interactions(train_path, f"{split} Training")

    check_pair_disjointness(
        train,
        validation,
        load_interactions(SPLIT_ROOT / "test.csv", "Test")
    )

    train_matrix = build_train_matrix(train)

    train_users = train["user_idx"].to_numpy(dtype=np.int64)
    train_items = train["item_idx"].to_numpy(dtype=np.int64)

    positive_keys = np.sort(
        train_users * N_ITEMS + train_items
    )

    output_dir = OUTPUT_ROOT / split
    output_dir.mkdir(parents=True, exist_ok=True)

    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last_checkpoint.pt"
    history_path = output_dir / "training_history.csv"
    config_path = output_dir / "config.json"
    summary_path = output_dir / "summary.json"

    config = {
        "model": "BPR-MF",
        "split": split,
        "seed": SEED,
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "embedding_dim": EMBEDDING_DIM,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "regularization": REG_WEIGHT,
        "optimizer": "Adam",
        "loss": "BPR",
        "negative_sampling": "Uniform over split-train-unobserved items",
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": PATIENCE,
        "minimum_improvement": MIN_DELTA,
        "evaluation": "Full ranking over all items",
        "top_k": TOP_K,
        "train_interactions": len(train),
        "validation_interactions": len(validation),
        "device": str(device)
    }

    atomic_json_save(config, config_path)

    model = BPRMF(
        N_USERS, N_ITEMS, EMBEDDING_DIM
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        threshold=MIN_DELTA,
        threshold_mode="abs",
        min_lr=1e-5
    )

    best_ndcg = -1.0
    best_epoch = 0
    best_validation = None
    patience_counter = 0

    history = []
    experiment_start = time.time()

    num_batches = int(np.ceil(len(train_users) / BATCH_SIZE))

    print(f"Training interactions: {len(train):,}")
    print(f"Validation users: {len(eval_users):,}")
    print(f"Batches per epoch: {num_batches}")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        epoch_start = time.time()

        permutation = rng.permutation(len(train_users))

        total_loss = 0.0
        total_samples = 0

        for start in range(0, len(permutation), BATCH_SIZE):
            indices = permutation[start:start + BATCH_SIZE]

            batch_users = train_users[indices]
            batch_pos = train_items[indices]

            batch_neg = sample_negative_items(
                batch_users, positive_keys, rng
            )

            users_t = torch.as_tensor(
                batch_users, dtype=torch.long, device=device
            )
            pos_t = torch.as_tensor(
                batch_pos, dtype=torch.long, device=device
            )
            neg_t = torch.as_tensor(
                batch_neg, dtype=torch.long, device=device
            )

            optimizer.zero_grad(set_to_none=True)

            pos_scores, neg_scores, reg = model(
                users_t, pos_t, neg_t
            )

            ranking_loss = -F.logsigmoid(
                pos_scores - neg_scores
            ).mean()

            loss = ranking_loss + REG_WEIGHT * reg

            loss.backward()
            optimizer.step()

            batch_n = len(indices)
            total_loss += loss.item() * batch_n
            total_samples += batch_n

        train_loss = total_loss / total_samples

        # Full ranking validation.
        validation_metrics = evaluate(
            model,
            validation,
            ground_truth,
            eval_users,
            train_matrix,
            device
        )

        current_ndcg = validation_metrics["NDCG@20"]
        scheduler.step(current_ndcg)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_time = time.time() - epoch_start

        record = {
            "split": split,
            "epoch": epoch,
            "train_loss": train_loss,
            "learning_rate": current_lr,
            "optimizer_updates": num_batches,
            "training_samples": total_samples,
            "epoch_time": epoch_time,
            **validation_metrics
        }

        history.append(record)

        print("\n" + "=" * 65)
        print(f"{split} | Epoch {epoch}/{MAX_EPOCHS}")
        print(f"Training Loss: {train_loss:.6f}")

        for key, value in validation_metrics.items():
            if key == "users_evaluated":
                print(f"{key}: {value:,}")
            else:
                print(f"{key}: {value:.6f}")

        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Optimizer Updates: {num_batches}")
        print(f"Epoch Time: {epoch_time:.2f}s")

        # Save the actual highest metric, independently of MIN_DELTA.
        raw_improvement = current_ndcg > best_ndcg
        significant_improvement = (
            current_ndcg > best_ndcg + MIN_DELTA
        )

        if raw_improvement:
            best_ndcg = current_ndcg
            best_epoch = epoch
            best_validation = validation_metrics

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                best_epoch,
                best_ndcg,
                best_validation,
                config
            )

            print(f"New raw best checkpoint saved: {best_ndcg:.6f}")

        if significant_improvement:
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"No significant improvement: {patience_counter}/{PATIENCE}")

        atomic_csv_save(
            pd.DataFrame(history),
            history_path
        )

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            best_epoch,
            best_ndcg,
            best_validation,
            config
        )

        if patience_counter >= PATIENCE:
            print("Early stopping triggered.")
            break

    summary = {
        "model": "BPR-MF",
        "split": split,
        "train_interactions": len(train),
        "last_epoch": epoch,
        "best_epoch": best_epoch,
        "best_validation_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "total_optimizer_updates": int(
            sum(x["optimizer_updates"] for x in history)
        ),
        "total_training_time_seconds": time.time() - experiment_start,
        "early_stopping": patience_counter >= PATIENCE,
        "best_checkpoint": str(best_path),
        "history": str(history_path)
    }

    atomic_json_save(summary, summary_path)

    print("\n========== SPLIT COMPLETED ==========")
    print(json.dumps(summary, indent=4, ensure_ascii=False))

    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary


# ============================================================
# 9. Main
# ============================================================

def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    device = get_device()

    validation, test = load_shared_evaluation_data()

    ground_truth, eval_users = prepare_ground_truth(validation)

    print("\n========== SPARSITY EXPERIMENT PLAN ==========")
    print("Splits:", SPLITS)
    print("Validation file:", SPLIT_ROOT / "validation.csv")
    print("Test file:", SPLIT_ROOT / "test.csv")
    print("Validation users:", len(eval_users))
    print("All experiments use the same validation/test targets.")

    all_summaries = []

    for split in SPLITS:
        summary = train_split(
            split=split,
            validation=validation,
            ground_truth=ground_truth,
            eval_users=eval_users,
            device=device
        )

        all_summaries.append(summary)

        rows = []
        for result in all_summaries:
            metrics = result["best_validation"]
            rows.append({
                "model": "BPR-MF",
                "split": result["split"],
                "train_interactions": result["train_interactions"],
                "best_epoch": result["best_epoch"],
                "Recall@10": metrics["Recall@10"],
                "NDCG@10": metrics["NDCG@10"],
                "Recall@20": metrics["Recall@20"],
                "NDCG@20": metrics["NDCG@20"],
                "training_time_minutes": (
                    result["total_training_time_seconds"] / 60
                )
            })

        atomic_csv_save(
            pd.DataFrame(rows),
            OUTPUT_ROOT / "validation_comparison.csv"
        )

    atomic_json_save(
        all_summaries,
        OUTPUT_ROOT / "all_summaries.json"
    )

    print("\nBPR-MF SPARSITY TRAINING COMPLETED.")
    print("Validation comparison:", OUTPUT_ROOT / "validation_comparison.csv")


if __name__ == "__main__":
    main()
