#!/usr/bin/env python3
"""
35_cold_start_generalization_audit.py

Post-hoc diagnostic for the Strict Item Cold-Start experiment.

Purpose:
- Explain why Cold-Start Enhanced LightGCN underperformed Content-Based.
- Quantify Validation-vs-Test cold-item distribution differences.
- Compare paired per-user performance by warm-history size and target-count strata.
- Compare per-item interaction concentration and frequency quantiles.
- Audit content-profile availability.

This is descriptive analysis only. It does not train, tune, or select a model.
Do not use test diagnostics to tune hyperparameters and then report the same
test set as an untouched final evaluation.

Inputs:
    data/splits/cold_start_rebalanced/warm_train.csv
    data/splits/cold_start_rebalanced/cold_validation_interactions_all.csv
    data/splits/cold_start_rebalanced/cold_validation_interactions_content.csv
    data/splits/cold_start_rebalanced/cold_test_interactions_all.csv
    data/splits/cold_start_rebalanced/cold_test_interactions_content.csv
    data/splits/cold_start_rebalanced/cold_validation_candidates.csv
    data/splits/cold_start_rebalanced/cold_test_candidates.csv
    experiments/results/cold_start_content_based/test_user_metrics.csv
    experiments/results/cold_start_lightgcn/test_user_metrics.csv
    experiments/results/cold_start_lightgcn/audit/user_metric_reproduction.csv
    experiments/results/cold_start_lightgcn/training_history.csv

Outputs:
    experiments/results/cold_start_comparison/diagnostics/
        item_distribution_summary.json
        item_frequency_comparison.csv
        user_segment_comparison.csv
        user_history_segment_comparison.csv
        model_gap_diagnostics.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Paths and configuration
# ============================================================

BASE = Path("data/splits/cold_start_rebalanced")
RESULTS = Path("experiments/results")
OUT = RESULTS / "cold_start_comparison" / "diagnostics"

WARM_TRAIN = BASE / "warm_train.csv"

VAL_ALL = BASE / "cold_validation_interactions_all.csv"
VAL_CONTENT = BASE / "cold_validation_interactions_content.csv"
TEST_ALL = BASE / "cold_test_interactions_all.csv"
TEST_CONTENT = BASE / "cold_test_interactions_content.csv"

VAL_CANDIDATES = BASE / "cold_validation_candidates.csv"
TEST_CANDIDATES = BASE / "cold_test_candidates.csv"

CB_USERS = RESULTS / "cold_start_content_based" / "test_user_metrics.csv"
LG_USERS = RESULTS / "cold_start_lightgcn" / "test_user_metrics.csv"
VAL_AUDIT_USERS = (
    RESULTS / "cold_start_lightgcn" / "audit" / "user_metric_reproduction.csv"
)
TRAIN_HISTORY = RESULTS / "cold_start_lightgcn" / "training_history.csv"

METRICS = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20"]


# ============================================================
# 2. Helpers
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def atomic_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def require_files(paths):
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required diagnostic inputs are missing:\n" + "\n".join(missing)
        )


def read_interactions(path, name):
    df = pd.read_csv(
        path,
        usecols=["user_idx", "item_idx"],
        dtype={"user_idx": np.int32, "item_idx": np.int32},
    )
    if df.empty:
        raise ValueError(f"{name} is empty.")
    if df.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError(f"{name} contains duplicate user-item pairs.")
    return df


def read_items(path, name):
    df = pd.read_csv(path, low_memory=False)
    col = next(
        (c for c in ["item_idx", "item_index", "item_id_idx",
                     "game_idx", "game_index"] if c in df.columns),
        None,
    )
    if col is None:
        raise ValueError(f"{name} has no recognizable item index column.")
    values = pd.to_numeric(df[col], errors="coerce")
    if values.isna().any():
        raise ValueError(f"{name} contains invalid item indices.")
    return np.sort(values.astype(np.int64).unique())


def gini(values):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.all(x == 0):
        return 0.0
    x = np.sort(np.maximum(x, 0))
    n = len(x)
    cumulative = np.cumsum(x)
    return float((n + 1 - 2 * np.sum(cumulative) / cumulative[-1]) / n)


def distribution_stats(counts):
    x = np.asarray(counts, dtype=np.float64)
    if len(x) == 0:
        return {"n_items": 0}
    return {
        "n_items": int(len(x)),
        "total_interactions": int(x.sum()),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "std": float(x.std()),
        "min": int(x.min()),
        "max": int(x.max()),
        "p10": float(np.quantile(x, 0.10)),
        "p25": float(np.quantile(x, 0.25)),
        "p50": float(np.quantile(x, 0.50)),
        "p75": float(np.quantile(x, 0.75)),
        "p90": float(np.quantile(x, 0.90)),
        "p95": float(np.quantile(x, 0.95)),
        "p99": float(np.quantile(x, 0.99)),
        "gini": gini(x),
        "top_10_items_interaction_share": float(
            np.sort(x)[-10:].sum() / x.sum()
        ) if x.sum() else 0.0,
    }


def summarize_item_split(interactions_all, interactions_content, candidates, name):
    all_counts = interactions_all.groupby("item_idx").size()
    content_counts = interactions_content.groupby("item_idx").size()

    # Include every item in the 1,005-item split partition where available,
    # including items with no content-filtered interactions.
    counts_all = all_counts.reindex(candidates, fill_value=0).to_numpy()
    counts_content = content_counts.reindex(candidates, fill_value=0).to_numpy()

    return {
        "split": name,
        "partition_items": int(len(candidates)),
        "items_with_all_interactions": int((counts_all > 0).sum()),
        "items_with_content_interactions": int((counts_content > 0).sum()),
        "all_interaction_frequency": distribution_stats(counts_all),
        "content_interaction_frequency": distribution_stats(counts_content),
    }


def add_segment(series, bins, labels):
    return pd.cut(series, bins=bins, labels=labels, include_lowest=True)


def grouped_user_metrics(df, group_col, model_cols):
    rows = []
    for group_value, part in df.groupby(group_col, observed=False):
        if len(part) == 0:
            continue
        row = {
            group_col: str(group_value),
            "users": int(len(part)),
            "test_targets": int(part["num_test_targets"].sum()),
        }
        for model, prefix in model_cols.items():
            for metric in METRICS:
                col = f"{metric}_{prefix}"
                row[f"{model}_{metric}"] = float(part[col].mean())
        for metric in METRICS:
            cb_col = f"{metric}_content_based"
            lg_col = f"{metric}_enhanced_lightgcn"
            row[f"Enhanced_minus_ContentBased_{metric}"] = float(
                (part[lg_col] - part[cb_col]).mean()
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================
# 3. Main
# ============================================================

def main():
    required = [
        WARM_TRAIN, VAL_ALL, VAL_CONTENT, TEST_ALL, TEST_CONTENT,
        VAL_CANDIDATES, TEST_CANDIDATES, CB_USERS, LG_USERS,
        VAL_AUDIT_USERS, TRAIN_HISTORY,
    ]
    require_files(required)
    OUT.mkdir(parents=True, exist_ok=True)

    print_section("LOADING INTERACTIONS AND CANDIDATES")
    warm = read_interactions(WARM_TRAIN, "Warm training")
    val_all = read_interactions(VAL_ALL, "Cold validation all")
    val_content = read_interactions(VAL_CONTENT, "Cold validation content")
    test_all = read_interactions(TEST_ALL, "Cold test all")
    test_content = read_interactions(TEST_CONTENT, "Cold test content")

    val_candidates = read_items(VAL_CANDIDATES, "Validation candidates")
    test_candidates = read_items(TEST_CANDIDATES, "Test candidates")

    print("Warm training interactions:", f"{len(warm):,}")
    print("Validation all/content:", f"{len(val_all):,}/{len(val_content):,}")
    print("Test all/content:", f"{len(test_all):,}/{len(test_content):,}")
    print("Validation/test candidates:", len(val_candidates), len(test_candidates))

    # Item-frequency distributions across the complete 1,005-item partitions.
    val_item_summary = summarize_item_split(
        val_all, val_content,
        # The candidate files contain only eligible games. The full partition
        # files are used below to recover all 1,005 item IDs.
        read_items(BASE / "cold_validation_items.csv", "Cold validation items"),
        "validation",
    )
    test_item_summary = summarize_item_split(
        test_all, test_content,
        read_items(BASE / "cold_test_items.csv", "Cold test items"),
        "test",
    )

    # Per-item table for both full cold partitions.
    val_counts_all = val_all.groupby("item_idx").size()
    val_counts_content = val_content.groupby("item_idx").size()
    test_counts_all = test_all.groupby("item_idx").size()
    test_counts_content = test_content.groupby("item_idx").size()

    val_full_items = read_items(
        BASE / "cold_validation_items.csv", "Cold validation items"
    )
    test_full_items = read_items(
        BASE / "cold_test_items.csv", "Cold test items"
    )

    item_rows = []
    for split_name, item_ids, all_counts, content_counts in [
        ("validation", val_full_items, val_counts_all, val_counts_content),
        ("test", test_full_items, test_counts_all, test_counts_content),
    ]:
        for item in item_ids:
            item_rows.append({
                "split": split_name,
                "item_idx": int(item),
                "all_interactions": int(all_counts.get(item, 0)),
                "content_interactions": int(content_counts.get(item, 0)),
            })

    item_df = pd.DataFrame(item_rows)
    item_df["frequency_bin"] = item_df.groupby("split")[
        "all_interactions"
    ].transform(
        lambda s: pd.qcut(
            s.rank(method="first"),
            q=5,
            labels=["Q1_low", "Q2", "Q3", "Q4", "Q5_high"],
        )
    )

    # Load paired per-user results from the two models.
    print_section("LOADING PAIRED PER-USER METRICS")
    cb = pd.read_csv(CB_USERS)
    lg = pd.read_csv(LG_USERS)

    required_user_cols = {
        "user_idx", "num_test_targets", *METRICS
    }
    for name, df in [("Content-Based", cb), ("Enhanced", lg)]:
        missing = required_user_cols.difference(df.columns)
        if missing:
            raise ValueError(f"{name} user metrics missing columns: {sorted(missing)}")
        if df.user_idx.duplicated().any():
            raise ValueError(f"{name} has duplicate user rows.")

    cb = cb[["user_idx", "num_test_targets"] + METRICS].copy()
    lg = lg[["user_idx", "num_test_targets"] + METRICS].copy()

    merged = cb.merge(
        lg,
        on="user_idx",
        how="inner",
        suffixes=("_content_based", "_enhanced_lightgcn"),
        validate="one_to_one",
    )

    if len(merged) != len(cb) or len(merged) != len(lg):
        raise ValueError("Model user sets differ.")
    if not np.array_equal(
        merged["num_test_targets_content_based"].to_numpy(),
        merged["num_test_targets_enhanced_lightgcn"].to_numpy(),
    ):
        raise ValueError("Per-user target counts differ.")

    merged["num_test_targets"] = merged["num_test_targets_content_based"]

    warm_history_counts = warm.groupby("user_idx").size()
    merged["warm_history_interactions"] = (
        merged.user_idx.map(warm_history_counts).fillna(0).astype(int)
    )

    # Segment users by number of warm interactions and number of test targets.
    merged["warm_history_segment"] = add_segment(
        merged["warm_history_interactions"],
        bins=[-1, 5, 10, 20, 50, 100, np.inf],
        labels=["0-5", "6-10", "11-20", "21-50", "51-100", "100+"],
    )
    merged["test_target_segment"] = add_segment(
        merged["num_test_targets"],
        bins=[0, 1, 2, 5, 10, 20, np.inf],
        labels=["1", "2", "3-5", "6-10", "11-20", "21+"],
    )

    # Normalize suffixed columns to consistent names for group helper.
    model_cols = {
        "Content-Based": "content_based",
        "Enhanced-LightGCN": "enhanced_lightgcn",
    }

    history_groups = grouped_user_metrics(
        merged, "warm_history_segment", model_cols
    )
    target_groups = grouped_user_metrics(
        merged, "test_target_segment", model_cols
    )

    # Compare model gaps overall and by user-level strata.
    overall = {}
    for metric in METRICS:
        cb_values = merged[f"{metric}_content_based"]
        lg_values = merged[f"{metric}_enhanced_lightgcn"]
        diff = lg_values - cb_values
        overall[metric] = {
            "content_based_macro": float(cb_values.mean()),
            "enhanced_macro": float(lg_values.mean()),
            "enhanced_minus_content_based": float(diff.mean()),
            "enhanced_better_user_fraction": float((diff > 0).mean()),
            "tie_user_fraction": float((diff == 0).mean()),
            "content_based_better_user_fraction": float((diff < 0).mean()),
        }

    # Training trajectory and best/last checkpoint information.
    history = pd.read_csv(TRAIN_HISTORY)
    trajectory = {
        "epochs_recorded": int(len(history)),
        "best_epoch_by_ndcg20": int(history.loc[
            history["NDCG@20"].idxmax(), "epoch"
        ]),
        "best_validation_ndcg20": float(history["NDCG@20"].max()),
        "last_epoch": int(history["epoch"].max()),
        "last_validation_ndcg20": float(
            history.sort_values("epoch").iloc[-1]["NDCG@20"]
        ),
        "content_gate_at_best_epoch": float(
            history.loc[history["NDCG@20"].idxmax(), "content_gate"]
        ),
        "learning_rate_at_best_epoch": float(
            history.loc[history["NDCG@20"].idxmax(), "learning_rate"]
        ),
    }

    # Candidate file sizes and target support.
    item_distribution = {
        "validation": val_item_summary,
        "test": test_item_summary,
        "candidate_counts": {
            "validation_content_eligible_candidates": int(len(val_candidates)),
            "test_content_eligible_candidates": int(len(test_candidates)),
            "candidate_item_overlap": int(
                np.intersect1d(val_candidates, test_candidates).size
            ),
        },
        "full_partition_item_overlap": int(
            np.intersect1d(val_full_items, test_full_items).size
        ),
        "item_frequency_comparison": {
            "validation_minus_test_total_interactions": int(
                len(val_all) - len(test_all)
            ),
            "validation_minus_test_content_interactions": int(
                len(val_content) - len(test_content)
            ),
        },
    }

    model_gap = {
        "overall_paired_user_metrics": overall,
        "user_count": int(len(merged)),
        "test_interaction_count": int(merged.num_test_targets.sum()),
        "training_trajectory": trajectory,
        "interpretation_guardrail": (
            "These are post-hoc descriptive diagnostics on the fixed test set. "
            "Do not tune the model using these results and then treat this same "
            "test set as an untouched final evaluation."
        ),
    }

    # Save outputs.
    atomic_json(item_distribution, OUT / "item_distribution_summary.json")
    atomic_csv(item_df, OUT / "item_frequency_comparison.csv")
    atomic_csv(history_groups, OUT / "user_history_segment_comparison.csv")
    atomic_csv(target_groups, OUT / "user_segment_comparison.csv")
    atomic_json(model_gap, OUT / "model_gap_diagnostics.json")

    print_section("COLD ITEM INTERACTION DISTRIBUTIONS")
    print(json.dumps(item_distribution, indent=4, ensure_ascii=False))

    print_section("OVERALL PAIRED USER PERFORMANCE")
    print(pd.DataFrame(overall).T.to_string(float_format=lambda x: f"{x:.6f}"))

    print_section("PERFORMANCE BY WARM HISTORY SIZE")
    print(history_groups.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print_section("PERFORMANCE BY NUMBER OF COLD TEST TARGETS")
    print(target_groups.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print_section("TRAINING TRAJECTORY")
    print(json.dumps(trajectory, indent=4, ensure_ascii=False))

    print_section("DIAGNOSTIC ANALYSIS COMPLETED")
    print("Output directory:", OUT)


if __name__ == "__main__":
    main()
