#!/usr/bin/env python3
"""
33_test_cold_start_content_based.py

Cold-Start Content-Based baseline evaluated under exactly the same
Strict Item Cold-Start test protocol as 31_test_cold_start_lightgcn.py.

IMPORTANT LEAKAGE PREVENTION:
- User profiles are rebuilt from Protocol C warm_train.csv only.
- Do NOT reuse experiments/results/content_based/user_profiles.npy because
  those profiles were built from Standard train.csv, which can contain
  interactions with items designated Cold in Protocol C.
- Only the 890 content-eligible Cold Test candidates are ranked.
- Ground truth comes only from cold_test_interactions_content.csv.
- No test interactions are used to construct user profiles or tune anything.

Method:
    user_profile[u] = mean(content_embedding[i] for i in warm_train positives)
    user_profile[u] = L2Normalize(user_profile[u])
    score(u, cold_item) = cosine(user_profile[u], content_embedding[cold_item])

Users without a valid warm content profile are retained and assigned zero
metrics. All test targets must belong to the declared Cold Test candidate set.

Inputs:
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/cold_test_interactions_content.csv
    data/splits/cold_start_rebalanced/warm_items.csv
    data/splits/cold_start_rebalanced/cold_validation_items.csv
    data/splits/cold_start_rebalanced/cold_test_items.csv
    data/splits/cold_start_rebalanced/cold_test_candidates.csv
    data/processed/content_embeddings/game_embeddings.npy
    data/processed/content_embeddings/content_features.csv
    data/processed/content_embeddings/embedding_config.json

Outputs:
    experiments/results/cold_start_content_based/
        user_profiles_warm_only.npy
        test_results.json
        test_user_metrics.csv
        test_rank_distribution.csv
        config.json
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


# ============================================================
# 1. Configuration
# ============================================================

N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384

TOP_K = [10, 20]
RANK_DIAGNOSTIC_MAX = 100
EVAL_BATCH_SIZE = 4096

SPLIT_DIR = Path("data/splits/cold_start_rebalanced")
WARM_TRAIN_FILE = SPLIT_DIR / "warm_train.csv"
TEST_FILE = SPLIT_DIR / "cold_test_interactions_content.csv"

WARM_ITEMS_FILE = SPLIT_DIR / "warm_items.csv"
COLD_VALIDATION_ITEMS_FILE = SPLIT_DIR / "cold_validation_items.csv"
COLD_TEST_ITEMS_FILE = SPLIT_DIR / "cold_test_items.csv"
COLD_TEST_CANDIDATES_FILE = SPLIT_DIR / "cold_test_candidates.csv"

CONTENT_DIR = Path("data/processed/content_embeddings")
CONTENT_EMBEDDINGS_FILE = CONTENT_DIR / "game_embeddings.npy"
CONTENT_FEATURES_FILE = CONTENT_DIR / "content_features.csv"
CONTENT_CONFIG_FILE = CONTENT_DIR / "embedding_config.json"

OUTPUT_DIR = Path("experiments/results/cold_start_content_based")


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_npy_save(array, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_item_indices(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(path, low_memory=False)
    possible_columns = [
        "item_idx", "item_index", "item_id_idx",
        "game_idx", "game_index",
    ]
    column = next((c for c in possible_columns if c in df.columns), None)

    if column is None:
        raise ValueError(
            f"No item index column in {path}. "
            f"Available columns: {list(df.columns)}"
        )

    values = pd.to_numeric(df[column], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} contains invalid item indices.")

    items = values.astype(np.int64).to_numpy()
    if len(items) == 0:
        raise ValueError(f"{name} is empty.")
    if items.min() < 0 or items.max() >= N_ITEMS:
        raise ValueError(f"{name} contains out-of-range item indices.")
    if len(np.unique(items)) != len(items):
        raise ValueError(f"{name} contains duplicate item indices.")

    return np.sort(items)


def load_interactions(path, name):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32},
    )

    if df.empty:
        raise ValueError(f"{name} is empty.")
    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"Duplicate user-item pairs in {name}.")
    if df.user_idx.min() < 0 or df.user_idx.max() >= N_USERS:
        raise ValueError(f"{name}: user_idx out of range.")
    if df.item_idx.min() < 0 or df.item_idx.max() >= N_ITEMS:
        raise ValueError(f"{name}: item_idx out of range.")

    return df


def dcg_from_hits(hits):
    return float(sum(
        hit / np.log2(rank + 2)
        for rank, hit in enumerate(hits)
    ))


# ============================================================
# 3. Load and validate strict Cold-Start protocol
# ============================================================

def load_protocol_data():
    required = [
        WARM_TRAIN_FILE,
        TEST_FILE,
        WARM_ITEMS_FILE,
        COLD_VALIDATION_ITEMS_FILE,
        COLD_TEST_ITEMS_FILE,
        COLD_TEST_CANDIDATES_FILE,
        CONTENT_EMBEDDINGS_FILE,
        CONTENT_FEATURES_FILE,
        CONTENT_CONFIG_FILE,
    ]
    for path in required:
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")

    warm_train = load_interactions(WARM_TRAIN_FILE, "Warm training interactions")
    test = load_interactions(TEST_FILE, "Cold test content interactions")

    warm_items = load_item_indices(WARM_ITEMS_FILE, "Warm items")
    cold_val_items = load_item_indices(
        COLD_VALIDATION_ITEMS_FILE, "Cold validation items"
    )
    cold_test_items = load_item_indices(
        COLD_TEST_ITEMS_FILE, "Cold test items"
    )
    candidates = load_item_indices(
        COLD_TEST_CANDIDATES_FILE, "Cold test candidates"
    )

    # Enforce mutually exclusive item partitions.
    if np.intersect1d(warm_items, cold_val_items).size:
        raise ValueError("Warm and cold-validation item sets overlap.")
    if np.intersect1d(warm_items, cold_test_items).size:
        raise ValueError("Warm and cold-test item sets overlap.")
    if np.intersect1d(cold_val_items, cold_test_items).size:
        raise ValueError("Cold-validation and cold-test item sets overlap.")

    warm_train_items = np.sort(
        warm_train.item_idx.unique().astype(np.int64)
    )
    if not np.isin(warm_train_items, warm_items).all():
        raise ValueError("warm_train.csv contains non-warm items.")

    if not np.isin(candidates, cold_test_items).all():
        raise ValueError("Cold test candidate catalog contains non-test items.")

    test_target_items = np.sort(test.item_idx.unique().astype(np.int64))
    outside_targets = np.setdiff1d(test_target_items, candidates)
    if len(outside_targets):
        raise ValueError(
            f"{len(outside_targets)} test target items fall outside candidates: "
            f"{outside_targets[:10].tolist()}"
        )

    # All evaluated users must have warm interaction history.
    warm_users = np.unique(warm_train.user_idx.to_numpy(dtype=np.int64))
    test_users = np.unique(test.user_idx.to_numpy(dtype=np.int64))
    users_without_warm_history = np.setdiff1d(test_users, warm_users)
    if len(users_without_warm_history):
        raise ValueError(
            f"{len(users_without_warm_history)} test users lack warm history."
        )

    with open(CONTENT_CONFIG_FILE, "r", encoding="utf-8") as f:
        content_config = json.load(f)

    if int(content_config.get("num_items", -1)) != N_ITEMS:
        raise ValueError("Content config num_items mismatch.")
    if int(content_config.get("embedding_dimension", -1)) != CONTENT_DIM:
        raise ValueError("Content config embedding dimension mismatch.")
    if content_config.get("row_alignment") != (
        "row index equals continuous item_idx"
    ):
        raise ValueError("Content embedding row alignment is not confirmed.")

    item_embeddings = np.array(
        np.load(CONTENT_EMBEDDINGS_FILE, mmap_mode="r"),
        dtype=np.float32,
        copy=True,
    )

    features = pd.read_csv(CONTENT_FEATURES_FILE, low_memory=False)
    if item_embeddings.shape != (N_ITEMS, CONTENT_DIM):
        raise ValueError(f"Unexpected content matrix shape: {item_embeddings.shape}")
    if len(features) != N_ITEMS or "item_idx" not in features.columns:
        raise ValueError("Invalid content feature table.")

    feature_indices = pd.to_numeric(
        features["item_idx"], errors="coerce"
    ).to_numpy()
    if not np.array_equal(feature_indices, np.arange(N_ITEMS)):
        raise ValueError("Content features are not aligned by item_idx.")

    if "has_any_content" not in features.columns:
        raise ValueError("Content features lack has_any_content.")

    has_content = features["has_any_content"].astype(bool).to_numpy()
    nonzero_embeddings = np.linalg.norm(item_embeddings, axis=1) > 1e-12

    if not np.array_equal(has_content, nonzero_embeddings):
        raise ValueError("Content availability flags disagree with embeddings.")
    if not np.isfinite(item_embeddings).all():
        raise ValueError("Content embeddings contain NaN or Inf.")
    if not has_content[candidates].all():
        raise ValueError("Cold test candidates include games without content.")

    ground_truth = {
        int(user): set(group.item_idx.astype(int).tolist())
        for user, group in test.groupby("user_idx", sort=False)
    }
    eval_users = np.asarray(sorted(ground_truth), dtype=np.int64)

    candidate_set = set(candidates.tolist())
    for user, targets in ground_truth.items():
        if not targets.issubset(candidate_set):
            raise ValueError(f"User {user} has a target outside candidates.")

    protocol = {
        "protocol": "Strict Item Cold-Start",
        "warm_items": int(len(warm_items)),
        "cold_validation_items": int(len(cold_val_items)),
        "cold_test_items": int(len(cold_test_items)),
        "cold_test_candidates_with_content": int(len(candidates)),
        "cold_test_items_without_content": int(
            len(cold_test_items) - len(candidates)
        ),
        "warm_training_interactions": int(len(warm_train)),
        "cold_test_content_interactions": int(len(test)),
        "test_users": int(len(eval_users)),
        "unique_test_target_items": int(len(test_target_items)),
        "targets_outside_candidates": 0,
        "warm_validation_overlap": 0,
        "warm_test_overlap": 0,
        "validation_test_overlap": 0,
        "test_users_without_warm_history": 0,
    }

    return {
        "warm_train": warm_train,
        "test": test,
        "warm_items": warm_items,
        "cold_val_items": cold_val_items,
        "cold_test_items": cold_test_items,
        "candidates": candidates,
        "item_embeddings": item_embeddings,
        "has_content": has_content,
        "content_config": content_config,
        "ground_truth": ground_truth,
        "eval_users": eval_users,
        "protocol": protocol,
    }


# ============================================================
# 4. Build user profiles from WARM TRAIN ONLY
# ============================================================

def build_warm_only_user_profiles(warm_train, item_embeddings, has_content):
    """
    Mean-pool content embeddings of content-bearing warm training positives.
    Cold validation/test interactions are never read by this function.
    """
    users = warm_train.user_idx.to_numpy(dtype=np.int32)
    items = warm_train.item_idx.to_numpy(dtype=np.int32)

    matrix = sp.csr_matrix(
        (
            np.ones(len(warm_train), dtype=np.float32),
            (users, items),
        ),
        shape=(N_USERS, N_ITEMS),
        dtype=np.float32,
    )
    matrix.eliminate_zeros()

    if matrix.nnz != len(warm_train):
        raise ValueError("Warm interaction matrix nnz mismatch.")

    content_history = matrix.copy()
    content_history.data = has_content[content_history.indices].astype(np.float32)
    content_history.eliminate_zeros()

    profile_sums = content_history @ item_embeddings
    profile_counts = np.asarray(
        content_history.sum(axis=1)
    ).reshape(-1)

    profiles = np.zeros((N_USERS, CONTENT_DIM), dtype=np.float32)
    valid = profile_counts > 0

    profiles[valid] = (
        profile_sums[valid] / profile_counts[valid, None]
    )

    norms = np.linalg.norm(profiles, axis=1)
    valid_profiles = norms > 1e-12
    profiles[valid_profiles] /= norms[valid_profiles, None]

    stats = {
        "profile_method": "Mean of content-bearing warm_train game embeddings",
        "profile_source": str(WARM_TRAIN_FILE),
        "training_interactions": int(len(warm_train)),
        "training_interactions_with_content": int(content_history.nnz),
        "users_with_content_history": int(valid.sum()),
        "users_with_valid_nonzero_profile": int(valid_profiles.sum()),
        "users_without_valid_profile": int((~valid_profiles).sum()),
    }

    return profiles, valid_profiles, stats


# ============================================================
# 5. Full-ranking Cold Test evaluation
# ============================================================

def evaluate_content_based(
    profiles,
    valid_profiles,
    item_embeddings,
    candidates,
    ground_truth,
    eval_users,
):
    candidate_embeddings = item_embeddings[candidates]

    if candidate_embeddings.shape != (len(candidates), CONTENT_DIM):
        raise ValueError("Unexpected candidate embedding shape.")

    # Both user profiles and item vectors are L2-normalized.
    # Therefore dot product is cosine similarity.
    profile_norms = np.linalg.norm(profiles, axis=1)
    item_norms = np.linalg.norm(candidate_embeddings, axis=1)

    if not np.allclose(profile_norms[valid_profiles], 1.0, atol=1e-4):
        raise ValueError("Valid user profiles are not L2-normalized.")
    if not np.allclose(item_norms, 1.0, atol=1e-4):
        raise ValueError("Candidate item embeddings are not L2-normalized.")

    recalls = {k: [] for k in TOP_K}
    ndcgs = {k: [] for k in TOP_K}
    user_rows = []

    rank_counts = np.zeros(RANK_DIAGNOSTIC_MAX + 1, dtype=np.int64)
    total_targets = 0
    users_with_ties = 0
    score_min = float("inf")
    score_max = float("-inf")
    score_sum = 0.0
    score_sq_sum = 0.0
    score_count = 0

    candidate_set = set(candidates.tolist())

    for start in range(0, len(eval_users), EVAL_BATCH_SIZE):
        batch_users = eval_users[start:start + EVAL_BATCH_SIZE]
        batch_profiles = profiles[batch_users]

        # (batch_users, content_dim) @ (content_dim, candidate_items)
        scores = batch_profiles @ candidate_embeddings.T

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite content-based scores.")

        for row, user in enumerate(batch_users):
            targets = ground_truth[int(user)]
            if not targets.issubset(candidate_set):
                raise ValueError(f"User {user} has target outside candidate set.")

            row_scores = scores[row]

            score_min = min(score_min, float(row_scores.min()))
            score_max = max(score_max, float(row_scores.max()))
            score_sum += float(row_scores.sum(dtype=np.float64))
            score_sq_sum += float(
                np.square(row_scores, dtype=np.float64).sum()
            )
            score_count += len(row_scores)

            if len(np.unique(row_scores)) < len(row_scores):
                users_with_ties += 1

            if not valid_profiles[user]:
                # No content-bearing warm history: no meaningful personalized
                # ranking. Keep the user in the macro-average with zero metrics.
                ranked_items = np.empty(0, dtype=np.int64)
                target_ranks = {}
                row_result = {
                    "user_idx": int(user),
                    "num_test_targets": int(len(targets)),
                    "has_valid_profile": False,
                    "hits_at_10": 0,
                    "hits_11_to_20": 0,
                    "hits_21_to_100": 0,
                    "hits_below_100": int(len(targets)),
                }
                for k in TOP_K:
                    recalls[k].append(0.0)
                    ndcgs[k].append(0.0)
                    row_result[f"Recall@{k}"] = 0.0
                    row_result[f"NDCG@{k}"] = 0.0
                user_rows.append(row_result)
                total_targets += len(targets)
                continue

            # Stable deterministic tie-breaking: score descending,
            # item_idx ascending.
            order = np.lexsort((candidates, -row_scores))
            ranked_items = candidates[order]

            target_ranks = {
                int(item): rank
                for rank, item in enumerate(ranked_items, start=1)
                if int(item) in targets
            }

            if len(target_ranks) != len(targets):
                raise RuntimeError(
                    f"Not all test targets ranked for user {user}."
                )

            total_targets += len(targets)
            for rank in target_ranks.values():
                if rank <= RANK_DIAGNOSTIC_MAX:
                    rank_counts[rank] += 1

            row_result = {
                "user_idx": int(user),
                "num_test_targets": int(len(targets)),
                "has_valid_profile": True,
                "hits_at_10": int(sum(r <= 10 for r in target_ranks.values())),
                "hits_11_to_20": int(sum(
                    10 < r <= 20 for r in target_ranks.values()
                )),
                "hits_21_to_100": int(sum(
                    20 < r <= 100 for r in target_ranks.values()
                )),
                "hits_below_100": int(sum(
                    r > 100 for r in target_ranks.values()
                )),
            }

            for k in TOP_K:
                top_k_items = ranked_items[:k]
                hits = [
                    1 if int(item) in targets else 0
                    for item in top_k_items
                ]

                recall = sum(hits) / len(targets)
                dcg = float(sum(
                    hit / np.log2(rank + 2)
                    for rank, hit in enumerate(hits)
                ))
                ideal_length = min(len(targets), k)
                idcg = float(sum(
                    1.0 / np.log2(rank + 2)
                    for rank in range(ideal_length)
                ))
                ndcg = dcg / idcg if idcg > 0 else 0.0

                recalls[k].append(recall)
                ndcgs[k].append(ndcg)
                row_result[f"Recall@{k}"] = recall
                row_result[f"NDCG@{k}"] = ndcg

            user_rows.append(row_result)

        processed = min(start + EVAL_BATCH_SIZE, len(eval_users))
        print(
            f"\rCold Content-Based test users: "
            f"{processed:,}/{len(eval_users):,}",
            end="",
            flush=True,
        )

    print()

    user_df = pd.DataFrame(user_rows)

    results = {
        "model": "Cold-Start Content-Based",
        "protocol": "Strict Item Cold-Start",
        "profile_method": "Mean pooling of warm_train content-bearing items",
        "profile_source": str(WARM_TRAIN_FILE),
        "similarity": "Cosine similarity",
        "users_evaluated": int(len(eval_users)),
        "users_with_valid_profiles": int(valid_profiles[eval_users].sum()),
        "users_without_valid_profiles": int((~valid_profiles[eval_users]).sum()),
        "test_interactions": int(sum(
            len(ground_truth[int(user)]) for user in eval_users
        )),
        "cold_test_candidates": int(len(candidates)),
        "total_validation_test_targets": int(total_targets),
        "evaluation": "Full ranking over the 890 content-eligible Cold Test candidates",
        "target_policy": (
            "All targets from cold_test_interactions_content.csv are included; "
            "all targets must belong to the cold-test candidate set."
        ),
        "masking": (
            "No candidate belongs to warm_train; no cold-test interactions "
            "are used to build user profiles."
        ),
    }

    for k in TOP_K:
        results[f"Recall@{k}"] = float(np.mean(recalls[k]))
        results[f"NDCG@{k}"] = float(np.mean(ndcgs[k]))

    score_mean = score_sum / score_count
    score_variance = max(score_sq_sum / score_count - score_mean ** 2, 0.0)

    results["score_diagnostics"] = {
        "score_min": score_min,
        "score_max": score_max,
        "score_mean": score_mean,
        "score_std": float(np.sqrt(score_variance)),
        "score_values_evaluated": int(score_count),
        "users_with_exact_score_ties": int(users_with_ties),
    }

    rank_rows = []
    for rank in range(1, RANK_DIAGNOSTIC_MAX + 1):
        count = int(rank_counts[rank])
        rank_rows.append({
            "rank": rank,
            "relevant_test_targets_at_rank": count,
            "fraction_of_all_test_targets": (
                count / total_targets if total_targets else 0.0
            ),
        })

    rank_summary = {
        "total_test_targets": int(total_targets),
        "targets_ranked_top10": int(rank_counts[1:11].sum()),
        "targets_ranked_11_to_20": int(rank_counts[11:21].sum()),
        "targets_ranked_21_to_100": int(rank_counts[21:101].sum()),
        "targets_ranked_below_100": int(
            total_targets - rank_counts[1:101].sum()
        ),
    }

    return results, user_df, pd.DataFrame(rank_rows), rank_summary


# ============================================================
# 6. Main
# ============================================================

def main():
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print_section("LOADING STRICT COLD-START DATA")
    data = load_protocol_data()

    print("Warm training interactions:", f"{len(data['warm_train']):,}")
    print("Cold test content interactions:", f"{len(data['test']):,}")
    print("Warm items:", f"{len(data['warm_items']):,}")
    print("Cold validation items:", f"{len(data['cold_val_items']):,}")
    print("Cold test items:", f"{len(data['cold_test_items']):,}")
    print("Cold test candidates:", f"{len(data['candidates']):,}")
    print("Test users:", f"{len(data['eval_users']):,}")
    print("Targets outside candidates: 0")
    print("Warm/cold item overlaps: 0")
    print("Test users without warm history: 0")

    print_section("BUILDING USER PROFILES FROM WARM TRAIN ONLY")
    profiles, valid_profiles, profile_stats = build_warm_only_user_profiles(
        data["warm_train"],
        data["item_embeddings"],
        data["has_content"],
    )
    print(json.dumps(profile_stats, indent=4, ensure_ascii=False))

    profiles_path = OUTPUT_DIR / "user_profiles_warm_only.npy"
    atomic_npy_save(profiles, profiles_path)

    print_section("RUNNING COLD-START CONTENT-BASED TEST")
    results, user_df, rank_df, rank_summary = evaluate_content_based(
        profiles=profiles,
        valid_profiles=valid_profiles,
        item_embeddings=data["item_embeddings"],
        candidates=data["candidates"],
        ground_truth=data["ground_truth"],
        eval_users=data["eval_users"],
    )

    results["profile_statistics"] = profile_stats
    results["protocol_checks"] = data["protocol"]
    results["content_embedding_model"] = data["content_config"].get("model_name")
    results["content_embeddings_sha256"] = sha256_file(
        CONTENT_EMBEDDINGS_FILE
    )
    results["warm_train_sha256"] = sha256_file(WARM_TRAIN_FILE)
    results["test_interactions_sha256"] = sha256_file(TEST_FILE)
    results["rank_summary"] = rank_summary
    results["runtime_seconds"] = float(time.time() - start_time)

    config = {
        "model": "Cold-Start Content-Based",
        "protocol": "Strict Item Cold-Start",
        "profile_method": (
            "Mean of content-bearing item embeddings from warm_train only"
        ),
        "profile_source": str(WARM_TRAIN_FILE),
        "content_embedding_model": data["content_config"].get("model_name"),
        "content_dimension": CONTENT_DIM,
        "num_users": N_USERS,
        "num_items": N_ITEMS,
        "candidate_count": int(len(data["candidates"])),
        "candidate_file": str(COLD_TEST_CANDIDATES_FILE),
        "test_interaction_file": str(TEST_FILE),
        "top_k": TOP_K,
        "evaluation": "Full ranking over cold-test content-eligible items",
        "users_without_valid_profile_policy": (
            "Retain users in macro-average with zero metrics"
        ),
        "seed": 42,
        "protocol_checks": data["protocol"],
    }

    atomic_json_save(results, OUTPUT_DIR / "test_results.json")
    atomic_json_save(config, OUTPUT_DIR / "config.json")
    atomic_json_save(
        {
            "model": "Cold-Start Content-Based",
            "test_results": results,
            "rank_summary": rank_summary,
            "user_profiles_file": str(profiles_path),
        },
        OUTPUT_DIR / "summary.json",
    )
    atomic_csv_save(user_df, OUTPUT_DIR / "test_user_metrics.csv")
    atomic_csv_save(rank_df, OUTPUT_DIR / "test_rank_distribution.csv")

    print_section("FINAL COLD-START CONTENT-BASED TEST RESULTS")
    print(json.dumps(results, indent=4, ensure_ascii=False))

    print_section("TEST TARGET RANK DISTRIBUTION")
    print(json.dumps(rank_summary, indent=4, ensure_ascii=False))

    print_section("COLD-START CONTENT-BASED TEST COMPLETED")
    print("User profiles:", profiles_path)
    print("Test results:", OUTPUT_DIR / "test_results.json")
    print("Summary:", OUTPUT_DIR / "summary.json")
    print("User metrics:", OUTPUT_DIR / "test_user_metrics.csv")
    print("Rank distribution:", OUTPUT_DIR / "test_rank_distribution.csv")
    print("Total runtime:", f"{time.time() - start_time:.2f}s")


if __name__ == "__main__":
    main()
