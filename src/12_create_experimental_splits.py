
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

SEED = 42

INTERACTION_FILE = (
    "data/processed/interactions_indexed.csv"
)

GAME_STATS_FILE = (
    "data/processed/game_stats.csv"
)

CONTENT_FILE = (
    "data/processed/game_content_indexed.csv"
)

OUTPUT_DIR = Path("data/splits")

SPARSITY_LEVELS = [
    1.0, 0.8, 0.6, 0.4, 0.2, 0.1
]


# ============================================================
# 2. Utility Functions
# ============================================================

def parse_bool(value):
    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


def save_csv(df, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    output = df.drop(
        columns=["_row_id"],
        errors="ignore"
    )

    output.to_csv(path, index=False)


def save_json(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


def split_summary(df):

    return {
        "interactions": int(len(df)),
        "users": int(df["user_idx"].nunique()),
        "items": int(df["item_idx"].nunique())
    }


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

    if interactions.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError(
            "Duplicate user-item pairs detected."
        )

    if interactions["user_idx"].isna().any():
        raise ValueError("Missing user indices.")

    if interactions["item_idx"].isna().any():
        raise ValueError("Missing item indices.")

    if games["item_idx"].duplicated().any():
        raise ValueError("Duplicate game statistics.")

    if content["item_idx"].duplicated().any():
        raise ValueError("Duplicate game content.")

    print("\nData loaded successfully.")

    print(f"Users: {interactions['user_idx'].nunique():,}")
    print(f"Games: {interactions['item_idx'].nunique():,}")
    print(f"Interactions: {len(interactions):,}")

    return interactions, games, content


# ============================================================
# 3. Protocol A: Standard Recommendation Split
# ============================================================

def create_standard_split(interactions):

    print("\n========== PROTOCOL A ==========")
    print("Creating Standard Recommendation Split...")

    rng = np.random.default_rng(SEED)

    df = interactions.reset_index(drop=True).copy()

    df["_row_id"] = np.arange(len(df))

    train_ids = set()
    val_ids = set()
    test_ids = set()

    # --------------------------------------------------------
    # 3.1 Per-user 80/10/10 splitting
    # --------------------------------------------------------

    for user_idx, group in df.groupby(
        "user_idx",
        sort=False
    ):

        indices = group["_row_id"].to_numpy()

        n = len(indices)

        # Users with fewer than 3 interactions
        # remain entirely in the training set.
        if n < 3:

            train_ids.update(indices.tolist())

            continue

        shuffled = rng.permutation(indices)

        n_val = max(1, int(round(n * 0.1)))
        n_test = max(1, int(round(n * 0.1)))

        n_train = n - n_val - n_test

        if n_train < 1:

            raise ValueError(
                f"Insufficient training interactions for user {user_idx}"
            )

        train_ids.update(shuffled[:n_train].tolist())

        val_ids.update(
            shuffled[n_train:n_train + n_val].tolist()
        )

        test_ids.update(
            shuffled[n_train + n_val:].tolist()
        )

    # --------------------------------------------------------
    # 3.2 Ensure every item has training interactions
    # --------------------------------------------------------

    print("Checking item training coverage...")

    train_df = df[
        df["_row_id"].isin(train_ids)
    ]

    warm_items = set(train_df["item_idx"])

    all_items = set(df["item_idx"])

    missing_items = all_items - warm_items

    moved_to_train = 0

    item_groups = df.groupby("item_idx")

    for item_idx in sorted(missing_items):

        group = item_groups.get_group(item_idx)

        candidates = group[
            ~group["_row_id"].isin(train_ids)
        ]["_row_id"].to_numpy()

        if len(candidates) == 0:

            raise ValueError(
                f"Cannot repair item {item_idx}"
            )

        selected = int(rng.choice(candidates))

        train_ids.add(selected)

        val_ids.discard(selected)

        test_ids.discard(selected)

        moved_to_train += 1

    # --------------------------------------------------------
    # 3.3 Construct final splits
    # --------------------------------------------------------

    train = df[
        df["_row_id"].isin(train_ids)
    ].copy()

    validation = df[
        df["_row_id"].isin(val_ids)
    ].copy()

    test = df[
        df["_row_id"].isin(test_ids)
    ].copy()

    # --------------------------------------------------------
    # 3.4 Integrity checks
    # --------------------------------------------------------

    assert len(train) + len(validation) + len(test) == len(df)

    assert set(train["_row_id"]).isdisjoint(
        set(validation["_row_id"])
    )

    assert set(train["_row_id"]).isdisjoint(
        set(test["_row_id"])
    )

    assert set(validation["_row_id"]).isdisjoint(
        set(test["_row_id"])
    )

    assert set(train["user_idx"]) == set(df["user_idx"])

    assert set(train["item_idx"]) == set(df["item_idx"])

    print("\nStandard Split Summary:")

    for name, subset in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test)
    ]:

        print(name, split_summary(subset))

    print(f"Items moved into training: {moved_to_train:,}")

    # --------------------------------------------------------
    # 3.5 Save
    # --------------------------------------------------------

    base = OUTPUT_DIR / "standard"

    save_csv(train, base / "train.csv")

    save_csv(validation, base / "validation.csv")

    save_csv(test, base / "test.csv")

    save_csv(
        pd.DataFrame({
            "item_idx": sorted(warm_items)
        }),
        base / "warm_items.csv"
    )

    summary = {
        "protocol": "Standard Recommendation",
        "seed": SEED,
        "train": split_summary(train),
        "validation": split_summary(validation),
        "test": split_summary(test),
        "items_moved_to_train": moved_to_train,
        "all_users_have_train_interaction": True,
        "all_items_have_train_interaction": True
    }

    save_json(summary, base / "summary.json")

    print("\nProtocol A completed.")

    return train, validation, test


# ============================================================
# 4. Protocol B: Interaction Sparsity
# ============================================================

def create_sparsity_splits(
    train,
    validation,
    test
):

    print("\n========== PROTOCOL B ==========")

    print("Creating Interaction Sparsity Splits...")

    rng = np.random.default_rng(SEED + 1)

    # --------------------------------------------------------
    # 4.1 Select mandatory edges
    # --------------------------------------------------------

    # Every user and every item must retain
    # at least one training interaction.

    mandatory = set()

    for _, group in train.groupby("user_idx"):

        selected = int(
            rng.choice(group["_row_id"].to_numpy())
        )

        mandatory.add(selected)

    for _, group in train.groupby("item_idx"):

        selected = int(
            rng.choice(group["_row_id"].to_numpy())
        )

        mandatory.add(selected)

    mandatory = np.array(
        sorted(mandatory),
        dtype=np.int64
    )

    all_ids = train["_row_id"].to_numpy()

    remaining = np.setdiff1d(
        all_ids,
        mandatory,
        assume_unique=True
    )

    rng.shuffle(remaining)

    print(f"Base training interactions: {len(train):,}")

    print(f"Mandatory edges: {len(mandatory):,}")

    # --------------------------------------------------------
    # 4.2 Fixed validation and test sets
    # --------------------------------------------------------

    base = OUTPUT_DIR / "sparsity"

    save_csv(
        validation,
        base / "validation.csv"
    )

    save_csv(
        test,
        base / "test.csv"
    )

    results = {}

    # --------------------------------------------------------
    # 4.3 Generate nested sparsity subsets
    # --------------------------------------------------------

    for retention in SPARSITY_LEVELS:

        label = f"S{int(retention * 100)}"

        target = int(round(len(train) * retention))

        if target < len(mandatory):

            raise ValueError(
                f"{label}: target edges {target:,} "
                f"are fewer than mandatory edges "
                f"{len(mandatory):,}"
            )

        extra_count = target - len(mandatory)

        selected_ids = np.concatenate([
            mandatory,
            remaining[:extra_count]
        ])

        subset = train[
            train["_row_id"].isin(selected_ids)
        ].copy()

        # ----------------------------------------------------
        # 4.4 Validate node coverage
        # ----------------------------------------------------

        assert len(subset) == target

        assert set(subset["user_idx"]) == set(
            train["user_idx"]
        )

        assert set(subset["item_idx"]) == set(
            train["item_idx"]
        )

        assert not subset.duplicated(
            ["user_idx", "item_idx"]
        ).any()

        # ----------------------------------------------------
        # 4.5 Save
        # ----------------------------------------------------

        save_csv(
            subset,
            base / label / "train.csv"
        )

        actual_retention = len(subset) / len(train)

        results[label] = {
            **split_summary(subset),
            "target_retention": retention,
            "actual_retention": actual_retention
        }

        print(
            f"{label}: "
            f"{len(subset):,} interactions, "
            f"{actual_retention:.2%} retained"
        )

    save_json(
        {
            "protocol": "Interaction Sparsity",
            "seed": SEED + 1,
            "base_training_interactions": len(train),
            "validation": split_summary(validation),
            "test": split_summary(test),
            "mandatory_edges": len(mandatory),
            "settings": results
        },
        base / "summary.json"
    )

    print("\nProtocol B completed.")


# ============================================================
# 5. Protocol C: Strict Item Cold-Start
# ============================================================

def create_cold_start_split(
    interactions,
    games,
    content
):

    print("\n========== PROTOCOL C ==========")

    print("Creating Strict Item Cold-Start Split...")

    rng = np.random.default_rng(SEED + 2)

    # --------------------------------------------------------
    # 5.1 Build item information table
    # --------------------------------------------------------

    content_fields = [
        "item_idx",
        "game_id",
        "has_tags",
        "has_genres",
        "has_description"
    ]

    item_info = games.merge(
        content[content_fields],
        on=["item_idx", "game_id"],
        how="left",
        validate="one_to_one"
    )

    for field in [
        "has_tags",
        "has_genres",
        "has_description"
    ]:

        item_info[field] = (
            item_info[field]
            .apply(parse_bool)
        )

    item_info["content_available"] = (
        item_info["has_tags"] |
        item_info["has_genres"] |
        item_info["has_description"]
    )

    # --------------------------------------------------------
    # 5.2 Frequency groups
    # --------------------------------------------------------

    def frequency_group(count):

        if count <= 5:
            return "Very_Low"

        if count <= 23:
            return "Low"

        if count <= 113:
            return "Medium"

        return "High"

    item_info["frequency_group"] = (
        item_info["interaction_count"]
        .apply(frequency_group)
    )

    # --------------------------------------------------------
    # 5.3 Stratified item-level split
    # --------------------------------------------------------

    warm_items = set()
    cold_val_items = set()
    cold_test_items = set()

    strata = item_info.groupby(
        ["frequency_group", "content_available"],
        sort=True
    )

    for (group_name, has_content), group in strata:

        item_ids = group["item_idx"].to_numpy().copy()

        rng.shuffle(item_ids)

        n = len(item_ids)

        if n < 3:

            warm_items.update(item_ids.tolist())

            continue

        n_val = max(1, int(round(n * 0.1)))

        n_test = max(1, int(round(n * 0.1)))

        n_warm = n - n_val - n_test

        warm_items.update(
            item_ids[:n_warm].tolist()
        )

        cold_val_items.update(
            item_ids[n_warm:n_warm + n_val].tolist()
        )

        cold_test_items.update(
            item_ids[n_warm + n_val:].tolist()
        )

    # --------------------------------------------------------
    # 5.4 Validate item-level separation
    # --------------------------------------------------------

    assert warm_items.isdisjoint(cold_val_items)

    assert warm_items.isdisjoint(cold_test_items)

    assert cold_val_items.isdisjoint(cold_test_items)

    assert (
        warm_items |
        cold_val_items |
        cold_test_items
    ) == set(item_info["item_idx"])

    # --------------------------------------------------------
    # 5.5 Construct warm training graph
    # --------------------------------------------------------

    warm_train = interactions[
        interactions["item_idx"].isin(warm_items)
    ].copy()

    warm_users = set(warm_train["user_idx"])

    # --------------------------------------------------------
    # 5.6 Construct cold validation/test interactions
    # --------------------------------------------------------

    cold_val_all = interactions[
        interactions["item_idx"].isin(cold_val_items)
    ].copy()

    cold_test_all = interactions[
        interactions["item_idx"].isin(cold_test_items)
    ].copy()

    # Users must have warm training interactions.
    cold_val_all = cold_val_all[
        cold_val_all["user_idx"].isin(warm_users)
    ].copy()

    cold_test_all = cold_test_all[
        cold_test_all["user_idx"].isin(warm_users)
    ].copy()

    # --------------------------------------------------------
    # 5.7 Content-eligible candidate pools
    # --------------------------------------------------------

    content_items = set(
        item_info.loc[
            item_info["content_available"],
            "item_idx"
        ]
    )

    cold_val_candidates = (
        cold_val_items & content_items
    )

    cold_test_candidates = (
        cold_test_items & content_items
    )

    cold_val_content = cold_val_all[
        cold_val_all["item_idx"].isin(
            cold_val_candidates
        )
    ].copy()

    cold_test_content = cold_test_all[
        cold_test_all["item_idx"].isin(
            cold_test_candidates
        )
    ].copy()

    # --------------------------------------------------------
    # 5.8 Leakage checks
    # --------------------------------------------------------

    assert set(warm_train["item_idx"]).isdisjoint(
        cold_val_items
    )

    assert set(warm_train["item_idx"]).isdisjoint(
        cold_test_items
    )

    assert set(cold_val_content["item_idx"]).issubset(
        cold_val_candidates
    )

    assert set(cold_test_content["item_idx"]).issubset(
        cold_test_candidates
    )

    assert set(cold_val_content["user_idx"]).issubset(
        warm_users
    )

    assert set(cold_test_content["user_idx"]).issubset(
        warm_users
    )

    # --------------------------------------------------------
    # 5.9 Save outputs
    # --------------------------------------------------------

    base = OUTPUT_DIR / "cold_start"

    save_csv(
        warm_train,
        base / "warm_train.csv"
    )

    save_csv(
        cold_val_all,
        base / "cold_validation_interactions_all.csv"
    )

    save_csv(
        cold_test_all,
        base / "cold_test_interactions_all.csv"
    )

    save_csv(
        cold_val_content,
        base / "cold_validation_interactions_content.csv"
    )

    save_csv(
        cold_test_content,
        base / "cold_test_interactions_content.csv"
    )

    save_csv(
        item_info[
            item_info["item_idx"].isin(warm_items)
        ],
        base / "warm_items.csv"
    )

    save_csv(
        item_info[
            item_info["item_idx"].isin(cold_val_items)
        ],
        base / "cold_validation_items.csv"
    )

    save_csv(
        item_info[
            item_info["item_idx"].isin(cold_test_items)
        ],
        base / "cold_test_items.csv"
    )

    save_csv(
        item_info[
            item_info["item_idx"].isin(
                cold_val_candidates
            )
        ],
        base / "cold_validation_candidates.csv"
    )

    save_csv(
        item_info[
            item_info["item_idx"].isin(
                cold_test_candidates
            )
        ],
        base / "cold_test_candidates.csv"
    )

    # --------------------------------------------------------
    # 5.10 Summary
    # --------------------------------------------------------

    summary = {

        "protocol": "Strict Item Cold-Start",

        "seed": SEED + 2,

        "warm_items": len(warm_items),

        "cold_validation_items": len(cold_val_items),

        "cold_test_items": len(cold_test_items),

        "warm_train": split_summary(warm_train),

        "cold_validation_all": split_summary(cold_val_all),

        "cold_test_all": split_summary(cold_test_all),

        "cold_validation_content": split_summary(
            cold_val_content
        ),

        "cold_test_content": split_summary(
            cold_test_content
        ),

        "content_eligible_validation_items": len(
            cold_val_candidates
        ),

        "content_eligible_test_items": len(
            cold_test_candidates
        ),

        "users_with_warm_interactions": len(warm_users),

        "cold_validation_users": int(
            cold_val_content["user_idx"].nunique()
        ),

        "cold_test_users": int(
            cold_test_content["user_idx"].nunique()
        ),

        "cold_item_training_leakage": 0
    }

    save_json(
        summary,
        base / "summary.json"
    )

    print("\nCold-Start Summary:")

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\nProtocol C completed.")


# ============================================================
# 6. Main
# ============================================================

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    interactions, games, content = load_data()

    # Internal row IDs are used to preserve split identity.
    interactions = interactions.reset_index(drop=True)

    interactions["_row_id"] = np.arange(
        len(interactions)
    )

    # Protocol A
    train, validation, test = (
        create_standard_split(interactions)
    )

    # Protocol B
    create_sparsity_splits(
        train,
        validation,
        test
    )

    # Protocol C
    create_cold_start_split(
        interactions,
        games,
        content
    )

    print("\n========================================")
    print("ALL EXPERIMENTAL SPLITS COMPLETED")
    print("========================================")
