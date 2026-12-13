#!/usr/bin/env python3
"""
34_compare_cold_start_models.py

Matched-protocol comparison for Strict Item Cold-Start Test:
- Cold-Start Content-Based (script 33)
- Cold-Start Content-Enhanced LightGCN (script 31)
- Random-ranking analytical expectation

The script uses per-user metric files so comparisons are paired on exactly
the same evaluated users. It checks target counts and user IDs before
calculating macro metrics and paired bootstrap confidence intervals.

No model is trained. No test labels are used to tune model parameters.
Test labels are used only for the final evaluation comparison.

Inputs:
    experiments/results/cold_start_content_based/test_results.json
    experiments/results/cold_start_content_based/test_user_metrics.csv
    experiments/results/cold_start_lightgcn/cold_test_results.json
    experiments/results/cold_start_lightgcn/test_user_metrics.csv

Outputs:
    experiments/results/cold_start_comparison/
        comparison_summary.json
        comparison_metrics.csv
        paired_user_differences.csv
        bootstrap_confidence_intervals.json
"""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

N_CANDIDATES_EXPECTED = 890
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 42
CONFIDENCE_LEVEL = 0.95

CB_DIR = Path("experiments/results/cold_start_content_based")
LG_DIR = Path("experiments/results/cold_start_lightgcn")
OUT_DIR = Path("experiments/results/cold_start_comparison")

CB_RESULTS = CB_DIR / "test_results.json"
CB_USERS = CB_DIR / "test_user_metrics.csv"

LG_RESULTS = LG_DIR / "cold_test_results.json"
LG_USERS = LG_DIR / "test_user_metrics.csv"

METRICS = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20"]


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Required result file missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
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


def load_user_metrics(path, model_name):
    if not path.exists():
        raise FileNotFoundError(f"{model_name} per-user metrics missing: {path}")

    df = pd.read_csv(path)
    required = {
        "user_idx",
        "num_test_targets",
        "Recall@10",
        "NDCG@10",
        "Recall@20",
        "NDCG@20",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{model_name} per-user file missing columns: {sorted(missing)}")

    if df["user_idx"].isna().any() or df["user_idx"].duplicated().any():
        raise ValueError(f"{model_name}: invalid or duplicate user_idx.")

    df["user_idx"] = df["user_idx"].astype(np.int64)
    df = df.sort_values("user_idx").reset_index(drop=True)

    for metric in METRICS:
        values = pd.to_numeric(df[metric], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise ValueError(f"{model_name}: invalid values in {metric}.")
        df[metric] = values.astype(np.float64)

    df["num_test_targets"] = pd.to_numeric(
        df["num_test_targets"], errors="raise"
    ).astype(np.int64)

    if (df["num_test_targets"] <= 0).any():
        raise ValueError(f"{model_name}: users with no test targets found.")

    return df


# ============================================================
# 3. Random-ranking expectation
# ============================================================

def expected_random_metrics(num_targets_per_user, n_candidates):
    """
    Exact expectation under a uniformly random permutation of N candidates.

    E[Recall@K] = K/N for every user with at least one relevant target.

    For NDCG, each rank has relevance probability m/N, where m is that
    user's number of relevant candidates. Therefore:
        E[DCG@K] = (m/N) * sum_{r=1..K} 1/log2(r+1)
    and IDCG is determined by min(m, K).
    """
    result = {}
    discounts = {
        k: np.asarray(
            [1.0 / np.log2(rank + 2) for rank in range(k)],
            dtype=np.float64,
        )
        for k in [10, 20]
    }

    for k in [10, 20]:
        result[f"Recall@{k}"] = float(k / n_candidates)

        per_user_ndcg = []
        for m in num_targets_per_user:
            expected_dcg = (m / n_candidates) * discounts[k].sum()
            ideal_length = min(int(m), k)
            idcg = sum(
                1.0 / np.log2(rank + 2)
                for rank in range(ideal_length)
            )
            per_user_ndcg.append(expected_dcg / idcg if idcg > 0 else 0.0)

        result[f"NDCG@{k}"] = float(np.mean(per_user_ndcg))

    return result


# ============================================================
# 4. Paired bootstrap
# ============================================================

def paired_bootstrap_ci(
    differences,
    repetitions=BOOTSTRAP_REPETITIONS,
    seed=BOOTSTRAP_SEED,
    confidence=CONFIDENCE_LEVEL,
):
    differences = np.asarray(differences, dtype=np.float64)
    if differences.ndim != 1 or len(differences) == 0:
        raise ValueError("Bootstrap requires a non-empty 1D difference array.")

    rng = np.random.default_rng(seed)
    n = len(differences)
    bootstrap_means = np.empty(repetitions, dtype=np.float64)

    # Chunk resampling to avoid allocating a repetitions x users matrix.
    chunk_size = 250
    offset = 0
    while offset < repetitions:
        current = min(chunk_size, repetitions - offset)
        indices = rng.integers(0, n, size=(current, n))
        bootstrap_means[offset:offset + current] = differences[indices].mean(axis=1)
        offset += current

    alpha = 1.0 - confidence
    lower = float(np.quantile(bootstrap_means, alpha / 2))
    upper = float(np.quantile(bootstrap_means, 1 - alpha / 2))

    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_level": confidence,
        "bootstrap_repetitions": repetitions,
        "bootstrap_seed": seed,
        "ci_excludes_zero": bool(lower > 0 or upper < 0),
        "positive_user_fraction": float(np.mean(differences > 0)),
        "negative_user_fraction": float(np.mean(differences < 0)),
        "zero_user_fraction": float(np.mean(differences == 0)),
    }


# ============================================================
# 5. Main comparison
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print_section("LOADING COLD-START TEST RESULTS")
    cb_result = load_json(CB_RESULTS)
    lg_result = load_json(LG_RESULTS)

    cb = load_user_metrics(CB_USERS, "Content-Based")
    lg = load_user_metrics(LG_USERS, "Content-Enhanced LightGCN")

    print("Content-Based users:", f"{len(cb):,}")
    print("Content-Enhanced LightGCN users:", f"{len(lg):,}")

    # Require exactly matched user sets and per-user ground-truth sizes.
    if not np.array_equal(cb["user_idx"].to_numpy(), lg["user_idx"].to_numpy()):
        cb_users = set(cb.user_idx)
        lg_users = set(lg.user_idx)
        raise ValueError(
            "User sets differ. "
            f"CB-only={len(cb_users-lg_users)}, "
            f"LightGCN-only={len(lg_users-cb_users)}"
        )

    if not np.array_equal(
        cb["num_test_targets"].to_numpy(),
        lg["num_test_targets"].to_numpy(),
    ):
        mismatch = int(np.sum(
            cb["num_test_targets"].to_numpy()
            != lg["num_test_targets"].to_numpy()
        ))
        raise ValueError(
            f"Per-user test target counts differ for {mismatch} users."
        )

    if len(cb) != int(cb_result["users_evaluated"]):
        raise ValueError("Content-Based result count does not match user CSV.")
    if len(lg) != int(lg_result["users_evaluated"]):
        raise ValueError("LightGCN result count does not match user CSV.")

    cb_candidates = int(cb_result["cold_test_candidates"])
    lg_candidates = int(lg_result["cold_test_candidates_with_content"])

    if cb_candidates != lg_candidates:
        raise ValueError(
            f"Candidate counts differ: CB={cb_candidates}, LG={lg_candidates}"
        )
    if cb_candidates != N_CANDIDATES_EXPECTED:
        raise ValueError(
            f"Expected {N_CANDIDATES_EXPECTED} candidates, got {cb_candidates}"
        )

    if int(cb_result["test_interactions"]) != int(lg_result["test_interactions"]):
        raise ValueError("Total test interaction counts differ.")

    # Merge paired per-user metrics.
    merged = cb[["user_idx", "num_test_targets"] + METRICS].merge(
        lg[["user_idx"] + METRICS],
        on="user_idx",
        how="inner",
        suffixes=("_content_based", "_enhanced_lightgcn"),
        validate="one_to_one",
    )

    if len(merged) != len(cb):
        raise ValueError("Paired merge lost users.")

    # Build summary table.
    random_expected = expected_random_metrics(
        merged["num_test_targets"].to_numpy(),
        cb_candidates,
    )

    rows = []
    for model_name, frame, suffix in [
        ("Content-Based", cb, None),
        ("Content-Enhanced LightGCN", lg, None),
    ]:
        for metric in METRICS:
            rows.append({
                "model": model_name,
                "metric": metric,
                "value": float(frame[metric].mean()),
                "users": int(len(frame)),
                "candidate_items": cb_candidates,
            })

    for metric in METRICS:
        rows.append({
            "model": "Random Ranking (expected)",
            "metric": metric,
            "value": random_expected[metric],
            "users": int(len(merged)),
            "candidate_items": cb_candidates,
        })

    comparison_metrics = pd.DataFrame(rows)

    # Paired differences: positive means Enhanced is better.
    paired_results = {}
    for metric in METRICS:
        cb_values = merged[f"{metric}_content_based"].to_numpy()
        lg_values = merged[f"{metric}_enhanced_lightgcn"].to_numpy()
        differences = lg_values - cb_values

        paired_results[metric] = paired_bootstrap_ci(differences)

        merged[f"{metric}_difference_enhanced_minus_content"] = differences

    # Compare recomputed macro means against JSON summaries.
    summary_checks = {}
    for metric in METRICS:
        cb_recomputed = float(cb[metric].mean())
        lg_recomputed = float(lg[metric].mean())
        cb_saved = float(cb_result[metric])
        lg_saved = float(lg_result[metric])

        summary_checks[metric] = {
            "content_based_json": cb_saved,
            "content_based_per_user_recomputed": cb_recomputed,
            "content_based_abs_difference": abs(cb_saved - cb_recomputed),
            "enhanced_json": lg_saved,
            "enhanced_per_user_recomputed": lg_recomputed,
            "enhanced_abs_difference": abs(lg_saved - lg_recomputed),
        }

        if abs(cb_saved - cb_recomputed) > 1e-6:
            raise ValueError(f"Content-Based JSON/CSV mismatch for {metric}.")
        if abs(lg_saved - lg_recomputed) > 1e-6:
            raise ValueError(f"Enhanced JSON/CSV mismatch for {metric}.")

    # Candidate and target metadata checks.
    protocol_comparison = {
        "protocol": "Strict Item Cold-Start",
        "content_based_candidate_count": cb_candidates,
        "enhanced_candidate_count": lg_candidates,
        "same_candidate_count": cb_candidates == lg_candidates,
        "content_based_users": int(len(cb)),
        "enhanced_users": int(len(lg)),
        "same_user_set": True,
        "same_per_user_ground_truth_counts": True,
        "test_interactions": int(cb_result["test_interactions"]),
        "all_targets_inside_candidate_set": (
            int(cb_result["protocol_checks"]["targets_outside_candidates"]) == 0
            and int(lg_result["protocol_checks"]["targets_outside_candidates"]) == 0
        ),
        "content_based_profile_source": cb_result["profile_source"],
        "content_based_profile_is_warm_only": (
            cb_result["profile_source"].endswith("warm_train.csv")
        ),
        "enhanced_checkpoint_epoch": int(lg_result["best_epoch"]),
    }

    # Basic interpretation, deliberately not a causal claim.
    metric_directions = {}
    for metric in METRICS:
        cb_mean = float(cb[metric].mean())
        lg_mean = float(lg[metric].mean())
        rand_mean = float(random_expected[metric])

        if lg_mean > cb_mean:
            relation = "enhanced_better_than_content_based"
        elif lg_mean < cb_mean:
            relation = "content_based_better_than_enhanced"
        else:
            relation = "tie"

        metric_directions[metric] = {
            "content_based": cb_mean,
            "content_enhanced_lightgcn": lg_mean,
            "random_expected": rand_mean,
            "enhanced_minus_content_based": lg_mean - cb_mean,
            "relative_change_percent": (
                (lg_mean - cb_mean) / cb_mean * 100.0
                if cb_mean != 0 else None
            ),
            "direction": relation,
            "enhanced_above_random_expectation": lg_mean > rand_mean,
        }

    report = {
        "comparison": "Matched Strict Item Cold-Start Test Comparison",
        "protocol": protocol_comparison,
        "metric_comparison": metric_directions,
        "paired_bootstrap": paired_results,
        "json_csv_consistency_checks": summary_checks,
        "random_ranking_expectation": random_expected,
        "input_sha256": {
            "content_based_results": sha256_file(CB_RESULTS),
            "content_based_user_metrics": sha256_file(CB_USERS),
            "enhanced_results": sha256_file(LG_RESULTS),
            "enhanced_user_metrics": sha256_file(LG_USERS),
        },
        "interpretation": (
            "The comparison is paired by user and uses identical test target "
            "counts and candidate catalog size. Bootstrap intervals quantify "
            "user-level metric differences; they do not establish causality."
        ),
    }

    atomic_csv_save(
        comparison_metrics,
        OUT_DIR / "comparison_metrics.csv",
    )
    atomic_csv_save(
        merged,
        OUT_DIR / "paired_user_differences.csv",
    )
    atomic_json_save(
        paired_results,
        OUT_DIR / "bootstrap_confidence_intervals.json",
    )
    atomic_json_save(
        report,
        OUT_DIR / "comparison_summary.json",
    )

    print_section("MATCHED PROTOCOL CHECKS")
    print(json.dumps(protocol_comparison, indent=4, ensure_ascii=False))

    print_section("COLD-START TEST METRIC COMPARISON")
    print(comparison_metrics.pivot(
        index="metric", columns="model", values="value"
    ).to_string(float_format=lambda x: f"{x:.6f}"))

    print_section("ENHANCED MINUS CONTENT-BASED — PAIRED BOOTSTRAP")
    print(json.dumps(paired_results, indent=4, ensure_ascii=False))

    print_section("FINAL INTERPRETATION")
    for metric, values in metric_directions.items():
        print(
            f"{metric}: Enhanced={values['content_enhanced_lightgcn']:.6f}, "
            f"Content-Based={values['content_based']:.6f}, "
            f"RandomExpected={values['random_expected']:.6f}, "
            f"Difference={values['enhanced_minus_content_based']:+.6f}"
        )

    print_section("COMPARISON COMPLETED")
    print("Summary:", OUT_DIR / "comparison_summary.json")
    print("Metrics:", OUT_DIR / "comparison_metrics.csv")
    print("Paired differences:", OUT_DIR / "paired_user_differences.csv")
    print("Bootstrap CIs:", OUT_DIR / "bootstrap_confidence_intervals.json")


if __name__ == "__main__":
    main()
