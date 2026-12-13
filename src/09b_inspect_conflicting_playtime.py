
import pandas as pd

FILE = "data/processed/interactions.csv"

df = pd.read_csv(
    FILE,
    dtype={
        "user_id": str,
        "game_id": str
    }
)

# Find all repeated user-game pairs.
pair_stats = (
    df.groupby(["user_id", "game_id"])
    .agg(
        occurrences=("playtime_forever", "size"),
        unique_playtimes=("playtime_forever", "nunique")
    )
    .reset_index()
)

# Identify pairs with inconsistent playtime.
conflicts = pair_stats[
    pair_stats["unique_playtimes"] > 1
]

print("========== CONFLICTING PAIRS ==========")

print(f"Conflicting pairs: {len(conflicts):,}")

for _, row in conflicts.iterrows():

    user_id = row["user_id"]
    game_id = row["game_id"]

    records = df[
        (df["user_id"] == user_id) &
        (df["game_id"] == game_id)
    ]

    print("\n--------------------------------")
    print(f"User ID: {user_id}")
    print(f"Game ID: {game_id}")

    print(
        records[
            ["user_id", "game_id", "playtime_forever"]
        ].to_string(index=False)
    )

print("\n========== INSPECTION COMPLETED ==========")
