#!/usr/bin/env python3
"""
Final Test Evaluation for the Content-Based Recommendation baseline.

This script mirrors the evaluation protocol used by 26_train_content_based.py:
- User profiles are loaded from the Standard training interactions.
- Item vectors are the fixed Sentence Transformer embeddings.
- Candidates are games with non-zero content embeddings.
- Standard training interactions are masked for each user.
- All Standard test targets remain in the Recall/NDCG denominator.
- Users without a valid content profile receive zero metrics and remain
  included in the macro-average.

Inputs:
    data/splits/standard/train.csv
    data/splits/standard/test.csv
    data/processed/content_embeddings/game_embeddings.npy
    experiments/results/content_based/user_profiles.npy
    experiments/results/content_based/validation_results.json

Output:
    experiments/results/content_based/test_results.json
    experiments/results/content_based/evaluation_summary.json
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


# ============================================================
# 1. Configuration
# ============================================================

N_USERS = 68403
N_ITEMS = 10050
EXPECTED_DIM = 384

TOP_K = [10, 20]
EVAL_BATCH_SIZE = 128

TRAIN_FILE = Path("data/splits/standard/train.csv")
TEST_FILE = Path("data/splits/standard/test.csv")

CONTENT_DIR = Path("data/processed/content_embeddings")
EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
FEATURES_FILE = CONTENT_DIR / "content_features.csv"

RESULT_DIR = Path("experiments/results/content_based")
USER_PROFILES_FILE = RESULT_DIR / "user_profiles.npy"
VALIDATION_RESULTS_FILE = RESULT_DIR / "validation_results.json"


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def choose_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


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
        raise ValueError(f"Duplicate user-item pairs found in {name}.")

    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"{name}: user_idx out of range.")

    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item_idx out of range.")

    return df


def check_disjointness(train, test):
    train_keys = np.sort(
        train.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + train.item_idx.to_numpy(dtype=np.int64)
    )
    test_keys = (
        test.user_idx.to_numpy(dtype=np.int64) * N_ITEMS
        + test.item_idx.to_numpy(dtype=np.int64)
    )

    positions = np.searchsorted(train_keys, test_keys)
    valid = positions < len(train_keys)
    overlap = np.zeros(len(test_keys), dtype=bool)
    overlap[valid] = train_keys[positions[valid]] == test_keys[valid]

    if overlap.any():
        raise ValueError(
            f"Training-test leakage detected: {int(overlap.sum())} pairs."
        )


def load_content_artifacts():
    for path in [EMBEDDINGS_FILE, FEATURES_FILE, USER_PROFILES_FILE]:
        if not path.exists():
            raise FileNotFoundError(f"Required file missing: {path}")

    # Copy read-only memmap data into writable float32 arrays.
    item_embeddings = np.array(
        np.load(EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )
    user_profiles = np.array(
        np.load(USER_PROFILES_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )

    features = pd.read_csv(FEATURES_FILE, low_memory=False)

    if item_embeddings.shape != (N_ITEMS, EXPECTED_DIM):
        raise ValueError(
            f"Item embedding shape {item_embeddings.shape}; "
            f"expected {(N_ITEMS, EXPECTED_DIM)}."
        )

    if user_profiles.shape != (N_USERS, EXPECTED_DIM):
        raise ValueError(
            f"User profile shape {user_profiles.shape}; "
            f"expected {(N_USERS, EXPECTED_DIM)}."
        )

    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Content feature table has an invalid row count/schema.")

    feature_indices = pd.to_numeric(
        features["item_idx"], errors="coerce"
    ).to_numpy()

    if not np.array_equal(feature_indices, np.arange(N_ITEMS)):
        raise ValueError("Content features are not aligned by item_idx.")

    if "has_any_content" not in features.columns:
        raise ValueError("content_features.csv lacks has_any_content.")

    has_content = features["has_any_content"].astype(bool).to_numpy()

    embedding_nonzero = np.linalg.norm(item_embeddings, axis=1) > 1e-12

    if not np.array_equal(has_content, embedding_nonzero):
        mismatch = int(np.sum(has_content != embedding_nonzero))
        raise ValueError(
            f"Content flags and embedding zero rows disagree: {mismatch} items."
        )

    if not np.isfinite(item_embeddings).all():
        raise ValueError("Item embeddings contain NaN or Inf.")

    if not np.isfinite(user_profiles).all():
        raise ValueError("User profiles contain NaN or Inf.")

    return item_embeddings, user_profiles, has_content


def build_train_matrix(train):
    matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (
                train.user_idx.to_numpy(),
                train.item_idx.to_numpy(),
            ),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    matrix.eliminate_zeros()

    if matrix.nnz != len(train):
        raise ValueError("Training matrix nnz mismatch.")

    return matrix


def prepare_ground_truth(test):
    ground_truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in test.groupby("user_idx", sort=False)
    }
    users = np.asarray(sorted(ground_truth), dtype=np.int64)
    return ground_truth, users


# ============================================================
# 3. Full-ranking Test Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    user_profiles,
    item_embeddings,
    has_content,
    ground_truth,
    test_users,
    train_matrix,
    device,
):
    user_tensor = torch.from_numpy(user_profiles).to(device)
    item_tensor = torch.from_numpy(item_embeddings).to(device)

    candidate_mask = torch.from_numpy(has_content).to(
        device=device,
        dtype=torch.bool,
    )

    profile_norms = np.linalg.norm(user_profiles, axis=1)
    valid_profile_mask = profile_norms > 1e-12

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    max_k = max(TOP_K)

    num_candidates = int(has_content.sum())

    if num_candidates < max_k:
        raise ValueError("Not enough content-eligible candidate items.")

    for start in range(0, len(test_users), EVAL_BATCH_SIZE):
        batch_users = test_users[start:start + EVAL_BATCH_SIZE]

        users_t = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device,
        )

        scores = (user_tensor[users_t] @ item_tensor.T).clone()

        # Exclude only each user's observed Standard training interactions.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen_items = train_matrix.indices[lo:hi]

            if len(seen_items):
                scores[row, seen_items] = -torch.inf

        # Restrict candidate catalog to games with usable content.
        scores[:, ~candidate_mask] = -torch.inf

        # Users without a valid profile remain in the evaluation with zero.
        invalid_rows = np.flatnonzero(~valid_profile_mask[batch_users])
        if len(invalid_rows):
            invalid_rows_t = torch.as_tensor(
                invalid_rows,
                dtype=torch.long,
                device=device,
            )
            scores[invalid_rows_t, :] = -torch.inf

        top_items = torch.topk(
            scores,
            k=max_k,
            dim=1,
        ).indices.cpu().numpy()

        for row, user in enumerate(batch_users):
            truth = ground_truth[int(user)]

            if not valid_profile_mask[user]:
                for k in TOP_K:
                    recalls[k].append(0.0)
                    ndcgs[k].append(0.0)
                continue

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
                    1.0 / np.log2(rank + 2)
                    for rank in range(ideal_length)
                )

                ndcg = dcg / idcg if idcg > 0 else 0.0

                recalls[k].append(recall)
                ndcgs[k].append(ndcg)

        processed = min(start + EVAL_BATCH_SIZE, len(test_users))
        print(
            f"\rEvaluated {processed:,}/{len(test_users):,} users",
            end="",
            flush=True,
        )

    print()

    results = {
        "model": "Content-Based",
        "profile_method": "Mean of training-positive game embeddings",
        "similarity": "Cosine similarity",
        "users_evaluated": int(len(test_users)),
        "users_with_valid_profiles": int(
            valid_profile_mask[test_users].sum()
        ),
        "users_without_valid_profiles": int(
            (~valid_profile_mask[test_users]).sum()
        ),
        "test_interactions": int(
            sum(len(ground_truth[int(u)]) for u in test_users)
        ),
        "content_eligible_items": num_candidates,
        "total_catalog_items": int(N_ITEMS),
        "evaluation": "Full ranking over content-eligible catalog items",
        "masking": "Standard training interactions excluded",
        "target_policy": (
            "All test targets remain in metric denominators, including "
            "targets without content metadata."
        ),
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 4. Main
# ============================================================

def main():
    start_time = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device()

    print_section("LOADING STANDARD TRAIN / TEST")

    train = load_interactions(TRAIN_FILE, "Standard training")
    test = load_interactions(TEST_FILE, "Standard test")
    check_disjointness(train, test)

    print("Training interactions:", f"{len(train):,}")
    print("Test interactions:", f"{len(test):,}")
    print("Training users:", f"{train.user_idx.nunique():,}")
    print("Training items:", f"{train.item_idx.nunique():,}")

    print_section("LOADING CONTENT ARTIFACTS")

    item_embeddings, user_profiles, has_content = load_content_artifacts()

    print("Item embedding shape:", item_embeddings.shape)
    print("User profile shape:", user_profiles.shape)
    print("Content-eligible items:", f"{int(has_content.sum()):,}")
    print("Items without content:", f"{int((~has_content).sum()):,}")

    train_matrix = build_train_matrix(train)
    ground_truth, test_users = prepare_ground_truth(test)

    valid_profiles = np.linalg.norm(user_profiles, axis=1) > 1e-12

    print("Test users:", f"{len(test_users):,}")
    print(
        "Test users with valid profiles:",
        f"{int(valid_profiles[test_users].sum()):,}",
    )

    # Ensure validation and test used the same evaluation policy.
    if VALIDATION_RESULTS_FILE.exists():
        with open(VALIDATION_RESULTS_FILE, "r", encoding="utf-8") as f:
            validation_results = json.load(f)

        if validation_results.get("content_eligible_items") != int(has_content.sum()):
            raise ValueError(
                "Validation and test content candidate counts differ."
            )

        if validation_results.get("masking") != (
            "Standard training interactions excluded"
        ):
            raise ValueError(
                "Validation masking protocol does not match test protocol."
            )

    print_section("RUNNING FINAL CONTENT-BASED TEST")

    test_results = evaluate(
        user_profiles=user_profiles,
        item_embeddings=item_embeddings,
        has_content=has_content,
        ground_truth=ground_truth,
        test_users=test_users,
        train_matrix=train_matrix,
        device=device,
    )

    # Compare validation and test metrics in one artifact.
    comparison = {
        "model": "Content-Based",
        "validation": validation_results if VALIDATION_RESULTS_FILE.exists() else None,
        "test": test_results,
    }

    atomic_json_save(
        test_results,
        RESULT_DIR / "test_results.json",
    )
    atomic_json_save(
        comparison,
        RESULT_DIR / "evaluation_summary.json",
    )

    print_section("FINAL CONTENT-BASED TEST RESULTS")
    print(json.dumps(test_results, indent=4, ensure_ascii=False))

    if VALIDATION_RESULTS_FILE.exists():
        print_section("VALIDATION VS TEST")
        for metric in [
            "Recall@10",
            "NDCG@10",
            "Recall@20",
            "NDCG@20",
        ]:
            val = validation_results[metric]
            tst = test_results[metric]
            print(
                f"{metric}: Validation={val:.6f} | "
                f"Test={tst:.6f} | Difference={tst - val:+.6f}"
            )

    print_section("TEST EVALUATION COMPLETED")
    print("Saved:", RESULT_DIR / "test_results.json")
    print("Saved:", RESULT_DIR / "evaluation_summary.json")
    print("Total runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
