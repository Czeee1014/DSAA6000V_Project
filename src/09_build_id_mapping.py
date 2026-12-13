
import pandas as pd
from pathlib import Path


# ============================================================
# 1. Configuration
# ============================================================

INTERACTION_FILE = "data/processed/interactions_deduplicated.csv"
CONTENT_FILE = "data/processed/game_content.csv"

OUTPUT_DIR = Path("data/processed")


# ============================================================
# 2. ID Sorting
# ============================================================

def numeric_sort_key(value):
    """
    Sort numeric Steam IDs numerically rather than lexicographically.
    """

    value = str(value)

    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


# ============================================================
# 3. Load Data
# ============================================================

def load_data():

    print("Loading interaction data...")

    interactions = pd.read_csv(
        INTERACTION_FILE,
        dtype={
            "user_id": str,
            "game_id": str
        }
    )

    print("Loading game content...")

    content = pd.read_csv(
        CONTENT_FILE,
        dtype={"game_id": str}
    )

    interactions["user_id"] = interactions["user_id"].str.strip()
    interactions["game_id"] = interactions["game_id"].str.strip()
    content["game_id"] = content["game_id"].str.strip()

    if interactions[["user_id", "game_id"]].isna().any().any():
        raise ValueError("Missing user_id or game_id in interactions.")

    if content["game_id"].isna().any():
        raise ValueError("Missing game_id in game content.")

    if content["game_id"].duplicated().any():
        raise ValueError("Duplicate game IDs in game content.")

    return interactions, content


# ============================================================
# 4. Build User and Item Mappings
# ============================================================

def build_mappings(interactions):

    print("\nBuilding ID mappings...")

    user_ids = sorted(
        interactions["user_id"].unique().tolist(),
        key=numeric_sort_key
    )

    item_ids = sorted(
        interactions["game_id"].unique().tolist(),
        key=numeric_sort_key
    )

    user_mapping = pd.DataFrame({
        "user_id": user_ids,
        "user_idx": range(len(user_ids))
    })

    item_mapping = pd.DataFrame({
        "game_id": item_ids,
        "item_idx": range(len(item_ids))
    })

    return user_mapping, item_mapping


# ============================================================
# 5. Generate Indexed Interactions
# ============================================================

def build_indexed_interactions(
    interactions,
    user_mapping,
    item_mapping
):

    print("\nConverting interactions to continuous indices...")

    user_map = dict(
        zip(user_mapping["user_id"], user_mapping["user_idx"])
    )

    item_map = dict(
        zip(item_mapping["game_id"], item_mapping["item_idx"])
    )

    result = interactions.copy()

    result["user_idx"] = result["user_id"].map(user_map)

    result["item_idx"] = result["game_id"].map(item_map)

    if result[["user_idx", "item_idx"]].isna().any().any():
        raise ValueError("Some IDs could not be mapped.")

    result["user_idx"] = result["user_idx"].astype("int64")

    result["item_idx"] = result["item_idx"].astype("int64")

    result["playtime_forever"] = pd.to_numeric(
        result["playtime_forever"],
        errors="raise"
    )

    result = result[
        [
            "user_id",
            "user_idx",
            "game_id",
            "item_idx",
            "playtime_forever"
        ]
    ]

    if result.duplicated(["user_idx", "item_idx"]).any():
        raise ValueError("Duplicate indexed user-item pairs detected.")

    return result


# ============================================================
# 6. Generate User Statistics
# ============================================================

def build_user_stats(indexed):

    print("\nCalculating user statistics...")

    stats = (
        indexed.groupby(
            ["user_idx", "user_id"],
            as_index=False
        )
        .agg(
            interaction_count=("item_idx", "count"),
            total_playtime=("playtime_forever", "sum"),
            average_playtime=("playtime_forever", "mean")
        )
        .sort_values("user_idx")
    )

    return stats


# ============================================================
# 7. Generate Game Statistics
# ============================================================

def build_game_stats(indexed, item_mapping):

    print("\nCalculating game statistics...")

    stats = (
        indexed.groupby(
            ["item_idx", "game_id"],
            as_index=False
        )
        .agg(
            interaction_count=("user_idx", "count"),
            unique_users=("user_idx", "nunique"),
            total_playtime=("playtime_forever", "sum"),
            average_playtime=("playtime_forever", "mean")
        )
        .sort_values("item_idx")
    )

    # Preserve all mapped games.
    stats = item_mapping.merge(
        stats,
        on=["game_id", "item_idx"],
        how="left",
        validate="one_to_one"
    )

    return stats


# ============================================================
# 8. Attach Item Indices to Game Content
# ============================================================

def build_indexed_content(content, item_mapping):

    print("\nMapping game content...")

    result = item_mapping.merge(
        content,
        on="game_id",
        how="left",
        validate="one_to_one"
    )

    if result["has_tags"].isna().any():
        raise ValueError("Some mapped games lack content records.")

    result = result.sort_values("item_idx")

    return result


# ============================================================
# 9. Save Outputs
# ============================================================

def save_outputs(
    user_mapping,
    item_mapping,
    indexed,
    user_stats,
    game_stats,
    indexed_content
):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    outputs = {
        "user_mapping.csv": user_mapping,
        "item_mapping.csv": item_mapping,
        "interactions_indexed.csv": indexed,
        "user_stats.csv": user_stats,
        "game_stats.csv": game_stats,
        "game_content_indexed.csv": indexed_content
    }

    print("\nSaving output files...")

    for filename, df in outputs.items():

        path = OUTPUT_DIR / filename

        df.to_csv(path, index=False)

        print(f"Saved: {path} ({len(df):,} rows)")


# ============================================================
# 10. Final Summary
# ============================================================

def print_summary(
    interactions,
    user_mapping,
    item_mapping,
    indexed
):

    n_users = len(user_mapping)
    n_items = len(item_mapping)
    n_interactions = len(indexed)

    matrix_size = n_users * n_items

    density = n_interactions / matrix_size

    sparsity = 1 - density

    print("\n========== ID MAPPING SUMMARY ==========")

    print(f"Users: {n_users:,}")
    print(f"Games: {n_items:,}")
    print(f"Positive interactions: {n_interactions:,}")

    print(f"\nUser index range: 0 - {n_users - 1}")
    print(f"Item index range: 0 - {n_items - 1}")

    print("\n========== INTERACTION MATRIX ==========")

    print(f"Matrix dimensions: {n_users:,} x {n_items:,}")

    print(f"Total possible entries: {matrix_size:,}")

    print(f"Observed interactions: {n_interactions:,}")

    print(f"Matrix density: {density:.6%}")

    print(f"Matrix sparsity: {sparsity:.6%}")

    print("\n========== DATA VALIDATION ==========")

    print(
        "User mapping complete:",
        indexed["user_idx"].notna().all()
    )

    print(
        "Item mapping complete:",
        indexed["item_idx"].notna().all()
    )

    print(
        "Unique indexed pairs:",
        not indexed.duplicated(
            ["user_idx", "item_idx"]
        ).any()
    )

    print("\n========== MAPPING COMPLETED ==========")


# ============================================================
# 11. Main
# ============================================================

if __name__ == "__main__":

    interactions, content = load_data()

    user_mapping, item_mapping = build_mappings(
        interactions
    )

    # Confirm that interaction and content item sets agree.
    interaction_games = set(interactions["game_id"])

    content_games = set(content["game_id"])

    if interaction_games != content_games:

        missing_content = interaction_games - content_games

        extra_content = content_games - interaction_games

        raise ValueError(
            f"Game ID mismatch. "
            f"Missing content: {len(missing_content)}, "
            f"Extra content: {len(extra_content)}"
        )

    indexed = build_indexed_interactions(
        interactions,
        user_mapping,
        item_mapping
    )

    user_stats = build_user_stats(indexed)

    game_stats = build_game_stats(
        indexed,
        item_mapping
    )

    indexed_content = build_indexed_content(
        content,
        item_mapping
    )

    save_outputs(
        user_mapping,
        item_mapping,
        indexed,
        user_stats,
        game_stats,
        indexed_content
    )

    print_summary(
        interactions,
        user_mapping,
        item_mapping,
        indexed
    )
