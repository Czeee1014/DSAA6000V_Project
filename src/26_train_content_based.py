#!/usr/bin/env python3
"""
Content-Based Recommendation baseline for DSAA6000V.

Method:
1. Load the pretrained game-content embeddings produced by script 25.
2. Build each user's profile as the mean of content embeddings for games
   observed in the Standard training interactions.
3. L2-normalize user profiles and rank content-eligible games by cosine
   similarity.
4. Mask each user's Standard training interactions.
5. Select no model parameters on the test set; evaluate on Standard validation.

Games without usable content have zero embeddings and are excluded from the
content-based candidate catalog. Their validation targets remain in the
Recall/NDCG denominator, so missing content is reflected in performance.
Users without any content-bearing training history receive zero metrics.

Input:
    data/splits/standard/train.csv
    data/splits/standard/validation.csv
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/game_ids.npy
    data/processed/content_embeddings/content_features.csv
    data/processed/content_embeddings/embedding_config.json
    data/processed/content_embeddings/coverage_report.json

Output:
    experiments/results/content_based/
        user_profiles.npy
        validation_results.json
        config.json
        summary.json
"""

import hashlib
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

SEED = 42

N_USERS = 68403
N_ITEMS = 10050
EXPECTED_DIM = 384

TOP_K = [10, 20]
EVAL_BATCH_SIZE = 128

TRAIN_FILE = Path("data/splits/standard/train.csv")
VALIDATION_FILE = Path("data/splits/standard/validation.csv")

CONTENT_DIR = Path("data/processed/content_embeddings")
EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
GAME_IDS_FILE = CONTENT_DIR / "game_ids.npy"
FEATURES_FILE = CONTENT_DIR / "content_features.csv"
EMBEDDING_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"
COVERAGE_FILE = CONTENT_DIR / "coverage_report.json"

OUTPUT_DIR = Path("experiments/results/content_based")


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


def atomic_npy_save(array, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def choose_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


# ============================================================
# 3. Load and validate data
# ============================================================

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

    if df["user_idx"].min() < 0 or df["user_idx"].max() >= N_USERS:
        raise ValueError(f"{name}: user_idx out of range.")

    if df["item_idx"].min() < 0 or df["item_idx"].max() >= N_ITEMS:
        raise ValueError(f"{name}: item_idx out of range.")

    return df


def check_no_overlap(train, validation):
    train_keys = np.sort(
        train["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + train["item_idx"].to_numpy(dtype=np.int64)
    )
    val_keys = (
        validation["user_idx"].to_numpy(dtype=np.int64) * N_ITEMS
        + validation["item_idx"].to_numpy(dtype=np.int64)
    )

    positions = np.searchsorted(train_keys, val_keys)
    valid = positions < len(train_keys)
    overlap = np.zeros(len(val_keys), dtype=bool)
    overlap[valid] = train_keys[positions[valid]] == val_keys[valid]

    if overlap.any():
        raise ValueError(
            f"Training-validation leakage detected: {int(overlap.sum())} pairs."
        )


def load_content_embeddings():
    required = [
        EMBEDDINGS_FILE,
        GAME_IDS_FILE,
        FEATURES_FILE,
        EMBEDDING_CONFIG_FILE,
        COVERAGE_FILE,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Required content artifact missing: {path}")

    print_section("LOADING CONTENT EMBEDDINGS")

    with open(EMBEDDING_CONFIG_FILE, "r", encoding="utf-8") as f:
        embedding_config = json.load(f)

    with open(COVERAGE_FILE, "r", encoding="utf-8") as f:
        coverage_report = json.load(f)

    embeddings = np.load(EMBEDDINGS_FILE, mmap_mode="r")
    game_ids = np.load(GAME_IDS_FILE, allow_pickle=True)
    features = pd.read_csv(FEATURES_FILE, low_memory=False)

    if embeddings.shape != (N_ITEMS, EXPECTED_DIM):
        raise ValueError(
            f"Embedding shape {embeddings.shape}; "
            f"expected {(N_ITEMS, EXPECTED_DIM)}."
        )

    if len(game_ids) != N_ITEMS or len(features) != N_ITEMS:
        raise ValueError("Game IDs/features do not contain exactly N_ITEMS rows.")

    if "item_idx" not in features.columns:
        raise ValueError("content_features.csv has no item_idx column.")

    feature_indices = pd.to_numeric(
        features["item_idx"], errors="coerce"
    ).to_numpy()

    if not np.array_equal(feature_indices, np.arange(N_ITEMS)):
        raise ValueError(
            "content_features.csv is not aligned to item_idx 0..N_ITEMS-1."
        )

    if embedding_config.get("row_alignment") != (
        "row index equals continuous item_idx"
    ):
        raise ValueError("Embedding config does not confirm item_idx row alignment.")

    if int(embedding_config.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Embedding config num_items mismatch.")

    if int(embedding_config.get("embedding_dimension", -1)) != EXPECTED_DIM:
        raise ValueError("Embedding config dimension mismatch.")

    if embedding_config.get("model_name") != (
        "sentence-transformers/all-MiniLM-L6-v2"
    ):
        print(
            "WARNING: embedding model differs from the expected "
            "all-MiniLM-L6-v2."
        )

    # Materialize float32 embeddings in item_idx order.
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if not np.isfinite(embeddings).all():
        raise ValueError("Embedding matrix contains NaN or Inf.")

    norms = np.linalg.norm(embeddings, axis=1)
    has_content = norms > 1e-12

    # Cross-check the explicit content coverage flag if present.
    if "has_any_content" in features.columns:
        feature_coverage = features["has_any_content"].astype(bool).to_numpy()
        if not np.array_equal(feature_coverage, has_content):
            mismatch = int(np.sum(feature_coverage != has_content))
            raise ValueError(
                f"Content coverage flags disagree with embedding zero rows: "
                f"{mismatch} items."
            )

    print("Embedding model:", embedding_config.get("model_name"))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dtype:", embeddings.dtype)
    print("Games with content:", int(has_content.sum()))
    print("Games without content:", int((~has_content).sum()))
    print("Coverage:", f"{has_content.mean() * 100:.2f}%")

    return embeddings, game_ids, features, has_content, embedding_config, coverage_report


# ============================================================
# 4. Build user content profiles
# ============================================================

def build_user_profiles(train, item_embeddings, has_content):
    """
    User profile = mean of content embeddings of training-positive games
    that have usable content. Profiles are L2-normalized afterwards.

    Interactions with games missing content are not used in the profile,
    but remain in the training interaction mask during evaluation.
    """
    print_section("BUILDING USER CONTENT PROFILES")

    rows = train["user_idx"].to_numpy(dtype=np.int32)
    cols = train["item_idx"].to_numpy(dtype=np.int32)

    train_matrix = sp.csr_matrix(
        (
            np.ones(len(train), dtype=np.float32),
            (rows, cols),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    train_matrix.eliminate_zeros()

    if train_matrix.nnz != len(train):
        raise ValueError("Training matrix nnz does not match interaction count.")

    # Ignore training items without content when constructing profiles.
    content_matrix = train_matrix.copy()
    content_matrix.data = has_content[content_matrix.indices].astype(np.float32)
    content_matrix.eliminate_zeros()

    # Dense user profile sum: (N_USERS, N_ITEMS) @ (N_ITEMS, DIM).
    profile_sums = content_matrix @ item_embeddings
    profile_counts = np.asarray(content_matrix.sum(axis=1)).reshape(-1)

    user_profiles = np.zeros(
        (N_USERS, item_embeddings.shape[1]),
        dtype=np.float32,
    )

    nonempty = profile_counts > 0
    user_profiles[nonempty] = (
        profile_sums[nonempty]
        / profile_counts[nonempty, None]
    )

    # L2-normalize profiles for cosine similarity.
    profile_norms = np.linalg.norm(user_profiles, axis=1)
    valid_profiles = profile_norms > 1e-12

    user_profiles[valid_profiles] /= profile_norms[
        valid_profiles, None
    ]

    print("Training interactions:", f"{len(train):,}")
    print("Training interactions with content:", f"{content_matrix.nnz:,}")
    print("Users with at least one content-bearing history item:",
          f"{int(nonempty.sum()):,}")
    print("Users with valid non-zero profiles:",
          f"{int(valid_profiles.sum()):,}")
    print("Users without usable content history:",
          f"{int((~valid_profiles).sum()):,}")
    print("User profile matrix:", user_profiles.shape)

    return user_profiles, train_matrix, {
        "training_interactions": int(len(train)),
        "training_interactions_with_content": int(content_matrix.nnz),
        "users_with_content_history": int(nonempty.sum()),
        "users_with_valid_profiles": int(valid_profiles.sum()),
        "users_without_valid_profiles": int((~valid_profiles).sum()),
    }


# ============================================================
# 5. Validation ground truth
# ============================================================

def prepare_ground_truth(validation):
    ground_truth = {
        int(user): set(group["item_idx"].astype(int).tolist())
        for user, group in validation.groupby("user_idx", sort=False)
    }

    eval_users = np.asarray(sorted(ground_truth.keys()), dtype=np.int64)
    return ground_truth, eval_users


# ============================================================
# 6. Full-catalog validation evaluation
# ============================================================

@torch.no_grad()
def evaluate_content_model(
    user_profiles,
    item_embeddings,
    has_content,
    ground_truth,
    eval_users,
    train_matrix,
    device,
):
    """
    Rank all content-eligible items (at most 8,891 in this dataset).
    Mask each user's Standard training interactions.

    Validation targets without metadata remain in the denominator and
    therefore cannot be hit by this content-only recommender.
    Users without a valid profile receive zero recommendations/metrics.
    """
    print_section("FULL-RANKING VALIDATION")

    user_tensor = torch.as_tensor(
        user_profiles,
        dtype=torch.float32,
        device=device,
    )
    item_tensor = torch.as_tensor(
        item_embeddings,
        dtype=torch.float32,
        device=device,
    )

    candidate_mask = torch.as_tensor(
        has_content,
        dtype=torch.bool,
        device=device,
    )

    valid_profile_mask = np.linalg.norm(user_profiles, axis=1) > 1e-12

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}

    max_k = max(TOP_K)
    content_candidate_count = int(has_content.sum())

    if content_candidate_count < max_k:
        raise ValueError("Fewer content candidates than max K.")

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]

        users_t = torch.as_tensor(
            batch_users,
            dtype=torch.long,
            device=device,
        )

        scores = user_tensor[users_t] @ item_tensor.T

        # Items without usable content are not candidates for this baseline.
        scores[:, ~candidate_mask] = -torch.inf

        # Mask only each user's observed Standard training interactions.
        for row, user in enumerate(batch_users):
            lo = train_matrix.indptr[user]
            hi = train_matrix.indptr[user + 1]
            seen_items = train_matrix.indices[lo:hi]

            if len(seen_items):
                scores[row, seen_items] = -torch.inf

        # A user without a usable content profile receives no valid ranking.
        batch_valid = valid_profile_mask[batch_users]
        if (~batch_valid).any():
            scores[torch.as_tensor(
                np.flatnonzero(~batch_valid),
                dtype=torch.long,
                device=device
            ), :] = -torch.inf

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

        if (start // EVAL_BATCH_SIZE + 1) % 50 == 0:
            print(
                f"\rEvaluated {min(start + EVAL_BATCH_SIZE, len(eval_users)):,}"
                f"/{len(eval_users):,} users",
                end="",
                flush=True,
            )

    print()

    results = {
        "model": "Content-Based",
        "profile_method": "Mean of training-positive game embeddings",
        "similarity": "Cosine similarity",
        "users_evaluated": int(len(eval_users)),
        "users_with_valid_profiles": int(
            valid_profile_mask[eval_users].sum()
        ),
        "users_without_valid_profiles": int(
            (~valid_profile_mask[eval_users]).sum()
        ),
        "content_eligible_items": content_candidate_count,
        "total_catalog_items": int(N_ITEMS),
        "validation_interactions": int(
            sum(len(ground_truth[int(u)]) for u in eval_users)
        ),
        "evaluation": "Full ranking over content-eligible catalog items",
        "masking": "Standard training interactions excluded",
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    return results


# ============================================================
# 7. Main
# ============================================================

def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device()

    print_section("LOADING STANDARD INTERACTIONS")

    train = load_interactions(TRAIN_FILE, "Standard training")
    validation = load_interactions(VALIDATION_FILE, "Standard validation")
    check_no_overlap(train, validation)

    print("Training interactions:", f"{len(train):,}")
    print("Validation interactions:", f"{len(validation):,}")
    print("Training users:", f"{train.user_idx.nunique():,}")
    print("Training items:", f"{train.item_idx.nunique():,}")

    (
        item_embeddings,
        game_ids,
        features,
        has_content,
        embedding_config,
        coverage_report,
    ) = load_content_embeddings()

    user_profiles, train_matrix, profile_stats = build_user_profiles(
        train,
        item_embeddings,
        has_content,
    )

    ground_truth, eval_users = prepare_ground_truth(validation)

    print("Validation users:", f"{len(eval_users):,}")

    validation_results = evaluate_content_model(
        user_profiles=user_profiles,
        item_embeddings=item_embeddings,
        has_content=has_content,
        ground_truth=ground_truth,
        eval_users=eval_users,
        train_matrix=train_matrix,
        device=device,
    )

    # Save reusable profiles, aligned by user_idx.
    profiles_path = OUTPUT_DIR / "user_profiles.npy"
    atomic_npy_save(user_profiles, profiles_path)

    config = {
        "model": "Content-Based Recommendation",
        "method": (
            "Mean aggregation of pretrained content embeddings "
            "from each user's Standard training-positive games"
        ),
        "similarity": "Cosine similarity",
        "user_profile_formula": (
            "normalize(mean(game_embeddings[item_idx] for content-bearing "
            "training interactions of each user))"
        ),
        "content_embedding_file": str(EMBEDDINGS_FILE),
        "content_features_file": str(FEATURES_FILE),
        "embedding_model": embedding_config.get("model_name"),
        "embedding_dimension": int(item_embeddings.shape[1]),
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "content_eligible_items": int(has_content.sum()),
        "missing_content_items": int((~has_content).sum()),
        "train_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE),
        "training_interactions": int(len(train)),
        "validation_interactions": int(len(validation)),
        "evaluation": "Full ranking",
        "candidate_policy": (
            "Only games with non-zero content embeddings are eligible; "
            "validation targets without content remain in metric denominators."
        ),
        "seen_item_masking": "Standard training interactions",
        "top_k": TOP_K,
        "profile_statistics": profile_stats,
        "input_embedding_sha256": sha256_file(EMBEDDINGS_FILE),
        "seed": SEED,
        "device": str(device),
    }

    summary = {
        **validation_results,
        "profile_statistics": profile_stats,
        "validation_results": validation_results,
        "user_profiles_file": str(profiles_path),
        "total_runtime_seconds": time.time() - start_time,
    }

    atomic_json_save(config, OUTPUT_DIR / "config.json")
    atomic_json_save(
        validation_results,
        OUTPUT_DIR / "validation_results.json",
    )
    atomic_json_save(summary, OUTPUT_DIR / "summary.json")

    print_section("CONTENT-BASED VALIDATION RESULTS")
    print(json.dumps(validation_results, indent=4, ensure_ascii=False))

    print_section("BUILD COMPLETED")
    print("User profiles:", profiles_path)
    print("Validation results:", OUTPUT_DIR / "validation_results.json")
    print("Config:", OUTPUT_DIR / "config.json")
    print("Summary:", OUTPUT_DIR / "summary.json")
    print("Total runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
