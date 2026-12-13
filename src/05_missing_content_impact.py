
import gzip
import json
import ast
import math
import numpy as np
import pandas as pd
from collections import Counter

USER_FILE = "data/raw/australian_users_items.json.gz"
ORIGINAL_META_FILE = "data/raw/steam_games.json.gz"
SUPPLEMENTARY_FILE = (
    "data/raw/steam_extended/data/train-00000-of-00001.parquet"
)


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)


def has_content(value):
    if value is None:
        return False

    if isinstance(value, float) and math.isnan(value):
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, dict)):
        return len(value) > 0

    return True


def load_interactions():
    game_counts = Counter()
    game_users = {}

    for record in read_records(USER_FILE):
        user_id = str(record.get("user_id", ""))

        if not user_id:
            continue

        seen = set()

        for item in record.get("items", []):
            game_id = item.get("item_id")

            if game_id is None:
                continue

            game_id = str(game_id).strip()

            playtime = float(
                item.get("playtime_forever", 0) or 0
            )

            if playtime > 0 and game_id not in seen:
                game_counts[game_id] += 1
                game_users.setdefault(game_id, set()).add(user_id)
                seen.add(game_id)

    return game_counts, game_users


def load_original_metadata():
    metadata = {}

    for record in read_records(ORIGINAL_META_FILE):
        game_id = record.get("id", record.get("item_id"))

        if game_id is None:
            continue

        game_id = str(game_id).strip()

        metadata[game_id] = {
            "tags": has_content(record.get("tags")),
            "genres": has_content(record.get("genres"))
        }

    return metadata


def load_supplementary_metadata():
    df = pd.read_parquet(SUPPLEMENTARY_FILE)

    df["appID"] = df["appID"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["appID"], keep="first")

    metadata = {}

    for _, row in df.iterrows():
        game_id = row["appID"]

        metadata[game_id] = {
            "tags": has_content(row.get("tags")),
            "detailed_description": has_content(
                row.get("detailed_description")
            ),
            "short_description": has_content(
                row.get("short_description")
            )
        }

    return metadata


def group_name(count):
    if count <= 5:
        return "Very Low (1-5)"
    elif count <= 23:
        return "Low (6-23)"
    elif count <= 113:
        return "Medium (24-113)"
    else:
        return "High (114+)"


def report_group(name, games, counts):
    selected = [counts[g] for g in games]

    print(
        f"{name:<20} "
        f"Games={len(games):>6,} | "
        f"Interactions={sum(selected):>9,}"
    )


if __name__ == "__main__":

    print("Loading interactions...")
    game_counts, game_users = load_interactions()

    print("Loading metadata...")
    original = load_original_metadata()
    supplementary = load_supplementary_metadata()

    all_games = set(game_counts)

    tagged_games = set()
    described_games = set()

    for game_id in all_games:
        old = original.get(game_id, {})
        new = supplementary.get(game_id, {})

        if old.get("tags") or new.get("tags"):
            tagged_games.add(game_id)

        if new.get("detailed_description"):
            described_games.add(game_id)

    missing_tags = all_games - tagged_games
    missing_descriptions = all_games - described_games

    total_interactions = sum(game_counts.values())

    print("\n========== CONTENT IMPACT ==========")

    print(f"Total games: {len(all_games):,}")
    print(f"Total positive interactions: {total_interactions:,}")

    for name, selected in [
        ("Tags available", tagged_games),
        ("Tags missing", missing_tags),
        ("Description available", described_games),
        ("Description missing", missing_descriptions)
    ]:
        interaction_count = sum(
            game_counts[g] for g in selected
        )

        user_count = len({
            u for g in selected
            for u in game_users.get(g, set())
        })

        print(f"\n{name}:")
        print(f"Games: {len(selected):,} "
              f"({len(selected) / len(all_games):.2%})")
        print(f"Interactions: {interaction_count:,} "
              f"({interaction_count / total_interactions:.2%})")
        print(f"Unique affected users: {user_count:,}")

    print("\n========== INTERACTION GROUPS ==========")

    groups = {
        "Very Low (1-5)": set(),
        "Low (6-23)": set(),
        "Medium (24-113)": set(),
        "High (114+)": set()
    }

    for game_id, count in game_counts.items():
        groups[group_name(count)].add(game_id)

    for name, games in groups.items():
        report_group(name, games, game_counts)

        missing = games & missing_tags
        missing_count = sum(game_counts[g] for g in missing)

        print(
            f"  Missing Tags: {len(missing):,} games, "
            f"{missing_count:,} interactions"
        )

    print("\n========== MISSING TAGS DISTRIBUTION ==========")

    values = np.array(
        [game_counts[g] for g in missing_tags],
        dtype=np.int64
    )

    if len(values):
        for q in [25, 50, 75, 90, 95]:
            print(f"P{q}: {np.percentile(values, q):.2f}")

        print(f"Mean: {values.mean():.2f}")
        print(f"Max: {values.max():,}")

    print("\n========== AUDIT COMPLETED ==========")
