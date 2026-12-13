import pandas as pd
from pathlib import Path



INPUT_FILE = "data/processed/interactions.csv"

OUTPUT_FILE = (
    "data/processed/interactions_deduplicated.csv"
)



def load_interactions():

    print("Loading original interactions...")

    df = pd.read_csv(
        INPUT_FILE,
        dtype={
            "user_id": str,
            "game_id": str
        }
    )

    df["user_id"] = df["user_id"].str.strip()
    df["game_id"] = df["game_id"].str.strip()

    df["playtime_forever"] = pd.to_numeric(
        df["playtime_forever"],
        errors="raise"
    )

    if df[["user_id", "game_id"]].isna().any().any():
        raise ValueError("Missing user_id or game_id detected.")

    if (df["playtime_forever"] <= 0).any():
        raise ValueError("Non-positive playtime detected.")

    return df



def diagnose_duplicates(df):

    print("\n========== DUPLICATE DIAGNOSIS ==========")

    total_rows = len(df)

    unique_pairs = df[
        ["user_id", "game_id"]
    ].drop_duplicates().shape[0]

    duplicate_pairs = total_rows - unique_pairs

    pair_counts = (
        df.groupby(
            ["user_id", "game_id"],
            sort=False
        )
        .size()
    )

    duplicated_pair_count = int(
        (pair_counts > 1).sum()
    )

    rows_involved = int(
        pair_counts[pair_counts > 1].sum()
    )

    print(f"Original rows: {total_rows:,}")
    print(f"Unique user-game pairs: {unique_pairs:,}")
    print(f"Duplicated pairs: {duplicated_pair_count:,}")
    print(f"Rows involved in duplicates: {rows_involved:,}")
    print(f"Redundant rows: {duplicate_pairs:,}")

    return unique_pairs, duplicate_pairs



def deduplicate_interactions(df):

    print("\n========== DEDUPLICATION ==========")

    print("Rule: One row per user-game pair.")
    print("Playtime rule: Keep maximum playtime.")

    result = (
        df.groupby(
            ["user_id", "game_id"],
            as_index=False,
            sort=False
        )
        .agg(
            playtime_forever=(
                "playtime_forever",
                "max"
            )
        )
    )

    if result.duplicated(
        ["user_id", "game_id"]
    ).any():

        raise ValueError(
            "Duplicate pairs remain after deduplication."
        )

    if (result["playtime_forever"] <= 0).any():

        raise ValueError(
            "Invalid playtime after deduplication."
        )

    return result



def validate_results(
    original,
    deduplicated,
    expected_unique_pairs
):

    print("\n========== VALIDATION ==========")

    original_users = set(original["user_id"])
    original_games = set(original["game_id"])

    final_users = set(deduplicated["user_id"])
    final_games = set(deduplicated["game_id"])

    assert len(deduplicated) == expected_unique_pairs

    assert not deduplicated.duplicated(
        ["user_id", "game_id"]
    ).any()

    assert original_users == final_users

    assert original_games == final_games

    print(
        "Unique user-game pairs:",
        len(deduplicated)
    )

    print(
        "Unique users preserved:",
        len(original_users) == len(final_users)
    )

    print(
        "Unique games preserved:",
        len(original_games) == len(final_games)
    )

    print(
        "Duplicate pairs remaining:",
        deduplicated.duplicated(
            ["user_id", "game_id"]
        ).sum()
    )

    print(
        "Positive playtime:",
        (deduplicated["playtime_forever"] > 0).all()
    )

    print("\nAll validation checks passed.")



def save_interactions(df):

    Path(OUTPUT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(f"\nSaved to: {OUTPUT_FILE}")



def print_summary(original, deduplicated):

    print("\n========== FINAL SUMMARY ==========")

    removed = len(original) - len(deduplicated)

    print(f"Original interactions: {len(original):,}")

    print(f"Final interactions: {len(deduplicated):,}")

    print(f"Removed redundant rows: {removed:,}")

    print(
        f"Unique users: "
        f"{deduplicated['user_id'].nunique():,}"
    )

    print(
        f"Unique games: "
        f"{deduplicated['game_id'].nunique():,}"
    )

    print(
        f"Average playtime: "
        f"{deduplicated['playtime_forever'].mean():.2f} minutes"
    )

    print("\n========== DEDUPLICATION COMPLETED ==========")



if __name__ == "__main__":

    original = load_interactions()

    expected_unique_pairs, redundant_rows = (
        diagnose_duplicates(original)
    )

    deduplicated = deduplicate_interactions(original)

    validate_results(
        original,
        deduplicated,
        expected_unique_pairs
    )

    save_interactions(deduplicated)

    print_summary(
        original,
        deduplicated
    )
