
import pandas as pd
import numpy as np

USER_FILE = "data/processed/user_stats.csv"
GAME_FILE = "data/processed/game_stats.csv"
CONTENT_FILE = "data/processed/game_content_indexed.csv"


def report_distribution(name, values):

    values = np.asarray(values)

    print(f"\n--- {name} ---")

    print(f"Count: {len(values):,}")
    print(f"Mean: {values.mean():.2f}")
    print(f"Median: {np.median(values):.2f}")
    print(f"Min: {values.min():,}")
    print(f"Max: {values.max():,}")

    for q in [10, 25, 50, 75, 90, 95, 99]:
        print(
            f"P{q}: {np.percentile(values, q):.2f}"
        )


def main():

    print("Loading statistics...")

    users = pd.read_csv(USER_FILE)
    games = pd.read_csv(
        GAME_FILE,
        dtype={"game_id": str}
    )
    content = pd.read_csv(
        CONTENT_FILE,
        dtype={"game_id": str}
    )

    print("\n========== BASIC STATISTICS ==========")

    print(f"Users: {len(users):,}")
    print(f"Games: {len(games):,}")
    print(
        f"Interactions: "
        f"{games['interaction_count'].sum():,}"
    )

    user_counts = users["interaction_count"].values
    game_counts = games["interaction_count"].values

    report_distribution(
        "User interaction distribution",
        user_counts
    )

    report_distribution(
        "Game interaction distribution",
        game_counts
    )

    print("\n========== STANDARD SPLIT ELIGIBILITY ==========")

    for threshold in [1, 2, 3, 5, 10]:

        eligible = (user_counts >= threshold).sum()

        print(
            f"Users with >= {threshold} interactions: "
            f"{eligible:,} "
            f"({eligible / len(users):.2%})"
        )

    print("\n========== SPARSITY ELIGIBILITY ==========")

    # A preliminary threshold for approximately
    # 10% training retention with at least one
    # retained training interaction.
    #
    # This is a feasibility estimate, not the
    # final experimental split rule.

    for threshold in [10, 12, 13, 15, 20]:

        eligible = (user_counts >= threshold).sum()

        print(
            f"Users with >= {threshold} total interactions: "
            f"{eligible:,}"
        )

    print("\n========== GAME FREQUENCY GROUPS ==========")

    groups = [
        ("Very Low (1-5)", 1, 5),
        ("Low (6-23)", 6, 23),
        ("Medium (24-113)", 24, 113),
        ("High (114+)", 114, float("inf"))
    ]

    merged = games.merge(
        content[
            [
                "item_idx",
                "has_tags",
                "has_description"
            ]
        ],
        on="item_idx",
        how="left",
        validate="one_to_one"
    )

    for name, lower, upper in groups:

        mask = (
            (merged["interaction_count"] >= lower) &
            (merged["interaction_count"] <= upper)
        )

        subset = merged[mask]

        print(f"\n{name}")

        print(f"Games: {len(subset):,}")

        print(
            f"Interactions: "
            f"{subset['interaction_count'].sum():,}"
        )

        print(
            f"Tags coverage: "
            f"{subset['has_tags'].mean():.2%}"
        )

        print(
            f"Description coverage: "
            f"{subset['has_description'].mean():.2%}"
        )

    print("\n========== COLD-START FEASIBILITY ==========")

    for field in ["has_tags", "has_description"]:

        count = merged[field].astype(bool).sum()

        print(
            f"{field}: {count:,} / {len(merged):,} "
            f"({count / len(merged):.2%})"
        )

    print("\n========== SPLIT AUDIT COMPLETED ==========")


if __name__ == "__main__":
    main()
