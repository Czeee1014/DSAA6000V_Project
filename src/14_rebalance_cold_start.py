
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SEED = 44

N_FREQUENCY_BINS = 20

N_SEARCH_TRIALS = 500

INTERACTION_FILE = (
    "data/processed/interactions_indexed.csv"
)

GAME_STATS_FILE = (
    "data/processed/game_stats.csv"
)

CONTENT_FILE = (
    "data/processed/game_content_indexed.csv"
)

# Only Protocol C is regenerated.
OUTPUT_DIR = Path(
    "data/splits/cold_start_rebalanced"
)

# Search objective:
# Minimize the difference between validation
# and test interaction totals.


# ============================================================
# 2. Utility Functions
# ============================================================

def parse_bool(value):

    if pd.isna(value):
        return False

    if isinstance(value, bool):
        return value

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def save_csv(df, filename):

    path = OUTPUT_DIR / filename

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(path, index=False)

    print(f"Saved: {path} ({len(df):,} rows)")


def save_json(data, filename):

    path = OUTPUT_DIR / filename

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(f"Saved: {path}")


def split_summary(df):

    return {
        "interactions": int(len(df)),
        "users": int(df["user_idx"].nunique()),
        "items": int(df["item_idx"].nunique())
    }


# ============================================================
# 3. Load Data
# ============================================================

def load_data():

    print("Loading indexed interactions...")

    interactions = pd.read_csv(
        INTERACTION_FILE,
        dtype={
            "user_id": str,
            "game_id": str
        }
    )

    print("Loading game statistics...")

    games = pd.read_csv(
        GAME_STATS_FILE,
        dtype={"game_id": str}
    )

    print("Loading game content...")

    content = pd.read_csv(
        CONTENT_FILE,
        dtype={"game_id": str}
    )

    # --------------------------------------------------------
    # Basic validation
    # --------------------------------------------------------

    if interactions.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError(
            "Duplicate user-item interactions detected."
        )

    if games["item_idx"].duplicated().any():

        raise ValueError(
            "Duplicate item indices in game statistics."
        )

    if content["item_idx"].duplicated().any():

        raise ValueError(
            "Duplicate item indices in game content."
        )

    if len(interactions) != 3246352:

        raise ValueError(
            "Unexpected interaction count. "
            f"Expected 3246352, got {len(interactions)}"
        )

    print("\nData loaded successfully.")

    print(f"Users: {interactions['user_idx'].nunique():,}")

    print(f"Games: {interactions['item_idx'].nunique():,}")

    print(f"Interactions: {len(interactions):,}")

    return interactions, games, content


# ============================================================
# 4. Build Item Information Table
# ============================================================

def build_item_info(games, content):

    print("\nBuilding item information table...")

    fields = [
        "item_idx",
        "game_id",
        "has_name",
        "has_tags",
        "has_genres",
        "has_description"
    ]

    item_info = games.merge(
        content[fields],
        on=["item_idx", "game_id"],
        how="left",
        validate="one_to_one"
    )

    for field in [
        "has_name",
        "has_tags",
        "has_genres",
        "has_description"
    ]:

        item_info[field] = (
            item_info[field].apply(parse_bool)
        )

    # Content availability:
    # Tags OR Genres OR Description.

    item_info["content_available"] = (
        item_info["has_tags"] |
        item_info["has_genres"] |
        item_info["has_description"]
    )

    if item_info["interaction_count"].isna().any():

        raise ValueError(
            "Missing interaction counts."
        )

    if len(item_info) != 10050:

        raise ValueError(
            f"Expected 10050 games, got {len(item_info)}"
        )

    if item_info["item_idx"].duplicated().any():

        raise ValueError(
            "Duplicate item indices."
        )

    print(
        f"Games with content: "
        f"{item_info['content_available'].sum():,}"
    )

    print(
        f"Games without content: "
        f"{(~item_info['content_available']).sum():,}"
    )

    return item_info


# ============================================================
# 5. Create Fine-Grained Frequency Strata
# ============================================================

def create_frequency_strata(item_info):

    print("\nCreating frequency strata...")

    # Rank items by interaction frequency.
    #
    # Using rank(method="first") allows qcut
    # to create approximately equal-sized bins
    # even when many games have identical counts.

    ranks = item_info[
        "interaction_count"
    ].rank(method="first")

    item_info["frequency_bin"] = pd.qcut(
        ranks,
        q=N_FREQUENCY_BINS,
        labels=False,
        duplicates="drop"
    ).astype(int)

    print(
        f"Frequency bins: "
        f"{item_info['frequency_bin'].nunique()}"
    )

    print("\nFrequency strata summary:")

    summary = (
        item_info.groupby("frequency_bin")
        .agg(
            games=("item_idx", "count"),
            min_interactions=("interaction_count", "min"),
            median_interactions=("interaction_count", "median"),
            max_interactions=("interaction_count", "max")
        )
    )

    print(summary.to_string())

    return item_info


# ============================================================
# 6. Allocate Exact Validation/Test Quotas
# ============================================================

def allocate_quotas(group_sizes, target_total):

    """
    Allocate approximately 10% of each stratum
    while ensuring the global validation/test
    item count reaches the exact target.
    """

    raw = np.asarray(group_sizes) * 0.10

    quotas = np.floor(raw).astype(int)

    remainders = raw - quotas

    remaining = target_total - int(quotas.sum())

    order = np.argsort(-remainders)

    for idx in order:

        if remaining <= 0:
            break

        quotas[idx] += 1

        remaining -= 1

    if remaining != 0:

        raise ValueError(
            "Could not allocate exact split quotas."
        )

    return quotas


# ============================================================
# 7. Generate One Candidate Split
# ============================================================

def generate_candidate(
    item_info,
    strata,
    val_quotas,
    test_quotas,
    seed
):

    rng = np.random.default_rng(seed)

    warm_items = set()

    val_items = set()

    test_items = set()

    for idx, (_, group) in enumerate(strata):

        item_ids = group["item_idx"].to_numpy().copy()

        rng.shuffle(item_ids)

        n_val = int(val_quotas[idx])

        n_test = int(test_quotas[idx])

        n_warm = (
            len(item_ids) - n_val - n_test
        )

        if n_warm < 1:

            raise ValueError(
                "Insufficient warm items in a stratum."
            )

        warm_items.update(
            item_ids[:n_warm].tolist()
        )

        val_items.update(
            item_ids[n_warm:n_warm + n_val].tolist()
        )

        test_items.update(
            item_ids[n_warm + n_val:].tolist()
        )

    return warm_items, val_items, test_items


# ============================================================
# 8. Evaluate Candidate Balance
# ============================================================

def evaluate_balance(
    item_info,
    val_items,
    test_items,
    strata
):

    count_map = item_info.set_index(
        "item_idx"
    )["interaction_count"]

    val_counts = count_map.loc[
        list(val_items)
    ].to_numpy()

    test_counts = count_map.loc[
        list(test_items)
    ].to_numpy()

    val_total = int(val_counts.sum())

    test_total = int(test_counts.sum())

    # Main objective: balance total interactions.
    total_difference = abs(
        np.log(
            (val_total + 1) /
            (test_total + 1)
        )
    )

    # Secondary objective:
    # balance interaction totals within each stratum.

    stratum_scores = []

    for _, group in strata:

        ids = set(group["item_idx"])

        val_subset = ids & val_items

        test_subset = ids & test_items

        if not val_subset or not test_subset:
            continue

        v = count_map.loc[
            list(val_subset)
        ].sum()

        t = count_map.loc[
            list(test_subset)
        ].sum()

        score = abs(
            np.log((v + 1) / (t + 1))
        )

        stratum_scores.append(score)

    local_difference = (
        float(np.mean(stratum_scores))
        if stratum_scores else 0.0
    )

    # Compare log-frequency quantiles.
    quantiles = [
        0.25, 0.50, 0.75, 0.90, 0.95, 0.99
    ]

    val_q = np.quantile(
        np.log1p(val_counts),
        quantiles
    )

    test_q = np.quantile(
        np.log1p(test_counts),
        quantiles
    )

    quantile_difference = float(
        np.mean(np.abs(val_q - test_q))
    )

    score = (
        total_difference
        + 0.25 * local_difference
        + 0.10 * quantile_difference
    )

    relative_total_difference = (
        abs(val_total - test_total) /
        max((val_total + test_total) / 2, 1)
    )

    return {
        "score": float(score),
        "validation_interactions": val_total,
        "test_interactions": test_total,
        "relative_total_difference": float(
            relative_total_difference
        ),
        "local_difference": float(local_difference),
        "quantile_difference": float(
            quantile_difference
        )
    }


# ============================================================
# 9. Search for Best Split
# ============================================================

def find_best_split(item_info):

    print("\n========== SPLIT OPTIMIZATION ==========")

    # Stratify by:
    # 1. Fine-grained interaction frequency.
    # 2. Content availability.

    strata = list(
        item_info.groupby(
            [
                "frequency_bin",
                "content_available"
            ],
            sort=True
        )
    )

    group_sizes = [
        len(group)
        for _, group in strata
    ]

    target_val = round(len(item_info) * 0.10)

    target_test = round(len(item_info) * 0.10)

    val_quotas = allocate_quotas(
        group_sizes,
        target_val
    )

    test_quotas = allocate_quotas(
        group_sizes,
        target_test
    )

    # Verify each stratum retains warm games.
    for idx, size in enumerate(group_sizes):

        if (
            val_quotas[idx] +
            test_quotas[idx]
            >= size
        ):

            raise ValueError(
                "A stratum has insufficient warm capacity."
            )

    print(f"Total games: {len(item_info):,}")

    print(f"Validation target: {target_val:,}")

    print(f"Test target: {target_test:,}")

    print(f"Number of strata: {len(strata)}")

    print(f"Search trials: {N_SEARCH_TRIALS}")

    best_score = float("inf")

    best_split = None

    best_metrics = None

    for trial in range(N_SEARCH_TRIALS):

        warm, val, test = generate_candidate(
            item_info,
            strata,
            val_quotas,
            test_quotas,
            seed=SEED + trial
        )

        metrics = evaluate_balance(
            item_info,
            val,
            test,
            strata
        )

        if metrics["score"] < best_score:

            best_score = metrics["score"]

            best_split = (
                warm,
                val,
                test
            )

            best_metrics = metrics

        if (trial + 1) % 100 == 0:

            print(
                f"Completed {trial + 1}/"
                f"{N_SEARCH_TRIALS} trials..."
            )

    warm, val, test = best_split

    print("\nBest split selected.")

    print(
        f"Validation interactions: "
        f"{best_metrics['validation_interactions']:,}"
    )

    print(
        f"Test interactions: "
        f"{best_metrics['test_interactions']:,}"
    )

    print(
        f"Relative interaction difference: "
        f"{best_metrics['relative_total_difference']:.2%}"
    )

    print(
        f"Optimization score: "
        f"{best_metrics['score']:.6f}"
    )

    return (
        warm,
        val,
        test,
        best_metrics
    )


# ============================================================
# 10. Construct Cold-Start Datasets
# ============================================================

def construct_cold_datasets(
    interactions,
    item_info,
    warm_items,
    val_items,
    test_items
):

    print("\n========== CONSTRUCTING COLD DATASETS ==========")

    content_items = set(
        item_info.loc[
            item_info["content_available"],
            "item_idx"
        ]
    )

    val_candidates = val_items & content_items

    test_candidates = test_items & content_items

    # Warm training graph.
    warm_train = interactions[
        interactions["item_idx"].isin(warm_items)
    ].copy()

    warm_users = set(warm_train["user_idx"])

    # Cold interactions.
    cold_val_all = interactions[
        interactions["item_idx"].isin(val_items)
    ].copy()

    cold_test_all = interactions[
        interactions["item_idx"].isin(test_items)
    ].copy()

    # Exclude users without warm training history.
    cold_val_all = cold_val_all[
        cold_val_all["user_idx"].isin(warm_users)
    ].copy()

    cold_test_all = cold_test_all[
        cold_test_all["user_idx"].isin(warm_users)
    ].copy()

    # Content-eligible interactions.
    cold_val_content = cold_val_all[
        cold_val_all["item_idx"].isin(val_candidates)
    ].copy()

    cold_test_content = cold_test_all[
        cold_test_all["item_idx"].isin(test_candidates)
    ].copy()

    # Candidate item information.
    warm_info = item_info[
        item_info["item_idx"].isin(warm_items)
    ].copy()

    val_info = item_info[
        item_info["item_idx"].isin(val_items)
    ].copy()

    test_info = item_info[
        item_info["item_idx"].isin(test_items)
    ].copy()

    val_candidate_info = item_info[
        item_info["item_idx"].isin(val_candidates)
    ].copy()

    test_candidate_info = item_info[
        item_info["item_idx"].isin(test_candidates)
    ].copy()

    return {
        "warm_train": warm_train,

        "cold_validation_all": cold_val_all,

        "cold_test_all": cold_test_all,

        "cold_validation_content": cold_val_content,

        "cold_test_content": cold_test_content,

        "warm_info": warm_info,

        "val_info": val_info,

        "test_info": test_info,

        "val_candidate_info": val_candidate_info,

        "test_candidate_info": test_candidate_info,

        "val_candidates": val_candidates,

        "test_candidates": test_candidates,

        "warm_users": warm_users
    }


# ============================================================
# 11. Leakage and Integrity Validation
# ============================================================

def validate_split(
    interactions,
    datasets,
    warm_items,
    val_items,
    test_items,
    item_info
):

    print("\n========== INTEGRITY VALIDATION ==========")

    warm_train = datasets["warm_train"]

    val_all = datasets["cold_validation_all"]

    test_all = datasets["cold_test_all"]

    # Item separation.
    assert warm_items.isdisjoint(val_items)

    assert warm_items.isdisjoint(test_items)

    assert val_items.isdisjoint(test_items)

    assert (
        warm_items |
        val_items |
        test_items
    ) == set(item_info["item_idx"])

    # Training leakage.
    train_items = set(warm_train["item_idx"])

    assert train_items.isdisjoint(val_items)

    assert train_items.isdisjoint(test_items)

    # User history.
    warm_users = set(warm_train["user_idx"])

    assert set(val_all["user_idx"]).issubset(
        warm_users
    )

    assert set(test_all["user_idx"]).issubset(
        warm_users
    )

    # Unique interactions.
    assert not warm_train.duplicated(
        ["user_idx", "item_idx"]
    ).any()

    # Content availability.
    for name in [
        "val_candidate_info",
        "test_candidate_info"
    ]:

        subset = datasets[name]

        available = (
            subset["has_tags"].apply(parse_bool) |
            subset["has_genres"].apply(parse_bool) |
            subset["has_description"].apply(parse_bool)
        )

        assert available.all()

    # Verify excluded interactions.
    all_cold = interactions[
        interactions["item_idx"].isin(
            val_items | test_items
        )
    ]

    eligible_users = set(warm_train["user_idx"])

    excluded = all_cold[
        ~all_cold["user_idx"].isin(eligible_users)
    ]

    print("Warm-Val overlap: 0")

    print("Warm-Test overlap: 0")

    print("Val-Test overlap: 0")

    print("Validation item leakage: 0")

    print("Test item leakage: 0")

    print(
        f"Excluded users' cold interactions: "
        f"{len(excluded):,}"
    )

    print(
        "All cold evaluation users have warm history: True"
    )

    print(
        "Content eligibility validation: PASSED"
    )

    return len(excluded)


# ============================================================
# 12. Frequency Distribution Report
# ============================================================

def frequency_report(
    item_info,
    warm_items,
    val_items,
    test_items
):

    print("\n========== FREQUENCY BALANCE REPORT ==========")

    rows = []

    for name, selected in [
        ("Warm", warm_items),
        ("Validation", val_items),
        ("Test", test_items)
    ]:

        subset = item_info[
            item_info["item_idx"].isin(selected)
        ]

        counts = subset["interaction_count"].to_numpy()

        rows.append({

            "split": name,

            "games": len(subset),

            "total_interactions": int(counts.sum()),

            "mean": float(np.mean(counts)),

            "median": float(np.median(counts)),

            "p75": float(np.percentile(counts, 75)),

            "p90": float(np.percentile(counts, 90)),

            "p95": float(np.percentile(counts, 95)),

            "p99": float(np.percentile(counts, 99)),

            "max": int(np.max(counts))
        })

        print(f"\n{name}")

        print(f"Games: {len(subset):,}")

        print(f"Interactions: {counts.sum():,}")

        for q in [25, 50, 75, 90, 95, 99]:

            print(
                f"P{q}: "
                f"{np.percentile(counts, q):.2f}"
            )

        print(f"Mean: {counts.mean():.2f}")

        print(f"Maximum: {counts.max():,}")

    report = pd.DataFrame(rows)

    save_csv(
        report,
        "frequency_balance.csv"
    )

    return report


# ============================================================
# 13. Save All Outputs
# ============================================================

def save_datasets(
    datasets,
    item_info,
    warm_items,
    val_items,
    test_items,
    metrics,
    excluded_interactions
):

    print("\n========== SAVING REBALANCED DATASETS ==========")

    save_csv(
        datasets["warm_train"],
        "warm_train.csv"
    )

    save_csv(
        datasets["cold_validation_all"],
        "cold_validation_interactions_all.csv"
    )

    save_csv(
        datasets["cold_test_all"],
        "cold_test_interactions_all.csv"
    )

    save_csv(
        datasets["cold_validation_content"],
        "cold_validation_interactions_content.csv"
    )

    save_csv(
        datasets["cold_test_content"],
        "cold_test_interactions_content.csv"
    )

    save_csv(
        datasets["warm_info"],
        "warm_items.csv"
    )

    save_csv(
        datasets["val_info"],
        "cold_validation_items.csv"
    )

    save_csv(
        datasets["test_info"],
        "cold_test_items.csv"
    )

    save_csv(
        datasets["val_candidate_info"],
        "cold_validation_candidates.csv"
    )

    save_csv(
        datasets["test_candidate_info"],
        "cold_test_candidates.csv"
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = {

        "protocol": "Strict Item Cold-Start Rebalanced",

        "seed": SEED,

        "frequency_bins": N_FREQUENCY_BINS,

        "search_trials": N_SEARCH_TRIALS,

        "stratification": [
            "interaction_frequency_quantile",
            "content_availability"
        ],

        "content_definition": (
            "has_tags OR has_genres OR has_description"
        ),

        "content_fields": [
            "tags",
            "genres",
            "description"
        ],

        "warm_items": len(warm_items),

        "cold_validation_items": len(val_items),

        "cold_test_items": len(test_items),

        "warm_train": split_summary(
            datasets["warm_train"]
        ),

        "cold_validation_all": split_summary(
            datasets["cold_validation_all"]
        ),

        "cold_test_all": split_summary(
            datasets["cold_test_all"]
        ),

        "cold_validation_content": split_summary(
            datasets["cold_validation_content"]
        ),

        "cold_test_content": split_summary(
            datasets["cold_test_content"]
        ),

        "content_eligible_validation_items": len(
            datasets["val_candidates"]
        ),

        "content_eligible_test_items": len(
            datasets["test_candidates"]
        ),

        "users_with_warm_interactions": len(
            datasets["warm_users"]
        ),

        "excluded_cold_interactions": (
            excluded_interactions
        ),

        "optimization": metrics,

        "cold_item_training_leakage": 0
    }

    save_json(summary, "summary.json")


# ============================================================
# 14. Main
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    interactions, games, content = load_data()

    item_info = build_item_info(
        games,
        content
    )

    item_info = create_frequency_strata(
        item_info
    )

    # Search for the best balanced split.
    (
        warm_items,
        val_items,
        test_items,
        metrics
    ) = find_best_split(item_info)

    print("\n========== FINAL ITEM COUNTS ==========")

    print(f"Warm: {len(warm_items):,}")

    print(f"Validation: {len(val_items):,}")

    print(f"Test: {len(test_items):,}")

    assert len(warm_items) == 8040

    assert len(val_items) == 1005

    assert len(test_items) == 1005

    # Construct datasets.
    datasets = construct_cold_datasets(
        interactions,
        item_info,
        warm_items,
        val_items,
        test_items
    )

    # Validate.
    excluded = validate_split(
        interactions,
        datasets,
        warm_items,
        val_items,
        test_items,
        item_info
    )

    # Report frequency distribution.
    frequency_report(
        item_info,
        warm_items,
        val_items,
        test_items
    )

    # Save outputs.
    save_datasets(
        datasets,
        item_info,
        warm_items,
        val_items,
        test_items,
        metrics,
        excluded
    )

    print("\n========================================")

    print("REBALANCED PROTOCOL C COMPLETED")

    print("Protocol A: UNCHANGED")

    print("Protocol B: UNCHANGED")

    print("Protocol C: REGENERATED")

    print("========================================")
