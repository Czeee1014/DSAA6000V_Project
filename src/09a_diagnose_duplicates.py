
import pandas as pd

FILE = "data/processed/interactions.csv"

print("Loading interactions...")

df = pd.read_csv(
    FILE,
    dtype={
        "user_id": str,
        "game_id": str
    }
)

print("\n========== BASIC STATISTICS ==========")

print(f"Total rows: {len(df):,}")

print(f"Unique users: {df['user_id'].nunique():,}")

print(f"Unique games: {df['game_id'].nunique():,}")

# Find globally duplicated user-game pairs.
duplicate_mask = df.duplicated(
    subset=["user_id", "game_id"],
    keep=False
)

duplicates = df[duplicate_mask].copy()

print("\n========== DUPLICATE ANALYSIS ==========")

print(f"Rows involved in duplicates: {len(duplicates):,}")

if len(duplicates) == 0:
    print("No duplicate pairs found.")
    raise SystemExit

pair_counts = (
    duplicates.groupby(
        ["user_id", "game_id"]
    )
    .size()
    .reset_index(name="occurrences")
)

print(f"Duplicated user-game pairs: {len(pair_counts):,}")

print(
    f"Maximum occurrences of one pair: "
    f"{pair_counts['occurrences'].max()}"
)

print("\n========== DUPLICATE FREQUENCY ==========")

print(
    pair_counts["occurrences"]
    .value_counts()
    .sort_index()
    .to_string()
)

# Inspect playtime consistency.
pair_stats = (
    duplicates.groupby(["user_id", "game_id"])
    .agg(
        occurrences=("playtime_forever", "size"),
        unique_playtimes=("playtime_forever", "nunique"),
        min_playtime=("playtime_forever", "min"),
        max_playtime=("playtime_forever", "max")
    )
    .reset_index()
)

print("\n========== PLAYTIME CONSISTENCY ==========")

print(
    "Pairs with identical playtime:",
    (pair_stats["unique_playtimes"] == 1).sum()
)

print(
    "Pairs with different playtime:",
    (pair_stats["unique_playtimes"] > 1).sum()
)

print("\n========== DUPLICATE EXAMPLES ==========")

examples = pair_counts.head(10)

for _, row in examples.iterrows():

    user_id = row["user_id"]
    game_id = row["game_id"]

    subset = df[
        (df["user_id"] == user_id) &
        (df["game_id"] == game_id)
    ]

    print(f"\nUser: {user_id}, Game: {game_id}")

    print(
        subset[
            ["user_id", "game_id", "playtime_forever"]
        ].to_string(index=False)
    )

print("\n========== DIAGNOSIS COMPLETED ==========")
