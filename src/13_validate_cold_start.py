
import pandas as pd
import numpy as np

BASE = "data/splits/cold_start_rebalanced/"
CONTENT_FILE = "data/processed/game_content_indexed.csv"
INTERACTION_FILE = "data/processed/interactions_indexed.csv"


def load_csv(name):
    return pd.read_csv(
        BASE + name,
        dtype={"game_id": str}
    )


def main():

    print("Loading cold-start data...")

    warm_items = load_csv("warm_items.csv")
    val_items = load_csv("cold_validation_items.csv")
    test_items = load_csv("cold_test_items.csv")

    val_candidates = load_csv(
        "cold_validation_candidates.csv"
    )

    test_candidates = load_csv(
        "cold_test_candidates.csv"
    )

    warm_train = load_csv("warm_train.csv")

    val_interactions = load_csv(
        "cold_validation_interactions_all.csv"
    )

    test_interactions = load_csv(
        "cold_test_interactions_all.csv"
    )

    content = pd.read_csv(CONTENT_FILE)

    original = pd.read_csv(INTERACTION_FILE)

    print("\n========== ITEM SEPARATION ==========")

    warm = set(warm_items["item_idx"])
    val = set(val_items["item_idx"])
    test = set(test_items["item_idx"])

    print("Warm-Val overlap:", len(warm & val))
    print("Warm-Test overlap:", len(warm & test))
    print("Val-Test overlap:", len(val & test))

    assert warm.isdisjoint(val)
    assert warm.isdisjoint(test)
    assert val.isdisjoint(test)

    print("\n========== TRAINING LEAKAGE ==========")

    train_items = set(warm_train["item_idx"])

    leakage_val = len(train_items & val)
    leakage_test = len(train_items & test)

    print("Validation item leakage:", leakage_val)
    print("Test item leakage:", leakage_test)

    assert leakage_val == 0
    assert leakage_test == 0

    print("\n========== CONTENT ELIGIBILITY ==========")

    for name, df in [
        ("Validation candidates", val_candidates),
        ("Test candidates", test_candidates)
    ]:

        tags = df["has_tags"].astype(bool)
        genres = df["has_genres"].astype(bool)
        description = df["has_description"].astype(bool)

        eligible = tags | genres | description

        genre_only = genres & ~tags & ~description

        print(f"\n{name}")
        print("Candidates:", len(df))
        print("Tags:", tags.sum())
        print("Genres:", genres.sum())
        print("Description:", description.sum())
        print("Genre-only games:", genre_only.sum())

        assert eligible.all()

    print("\n========== COLD INTERACTION COVERAGE ==========")

    for name, df in [
        ("Validation", val_interactions),
        ("Test", test_interactions)
    ]:

        print(f"\n{name}")
        print("Interactions:", len(df))
        print("Users:", df["user_idx"].nunique())
        print("Items:", df["item_idx"].nunique())

        print(
            "Users with warm history:",
            df["user_idx"].isin(
                set(warm_train["user_idx"])
            ).all()
        )

    # Count interactions excluded because their
    # users have no warm training history.
    all_cold_ids = val | test

    raw_cold = original[
        original["item_idx"].isin(all_cold_ids)
    ]

    warm_users = set(warm_train["user_idx"])

    eligible_cold = raw_cold[
        raw_cold["user_idx"].isin(warm_users)
    ]

    excluded = len(raw_cold) - len(eligible_cold)

    print("\nExcluded cold interactions:", excluded)

    print("\n========== FREQUENCY DISTRIBUTION ==========")

    for name, df in [
        ("Validation", val_items),
        ("Test", test_items)
    ]:

        counts = df["interaction_count"].to_numpy()

        print(f"\n{name}")

        print("Total interactions:", counts.sum())

        for q in [25, 50, 75, 90, 95, 99]:
            print(
                f"P{q}: {np.percentile(counts, q):.2f}"
            )

        print("Mean:", counts.mean())
        print("Median:", np.median(counts))
        print("Maximum:", counts.max())

    print("\n========== AUDIT PASSED ==========")


if __name__ == "__main__":
    main()
