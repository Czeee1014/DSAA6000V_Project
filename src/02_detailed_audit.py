
import gzip
import json
import ast
import numpy as np
from collections import Counter

USER_FILE = "data/raw/australian_users_items.json.gz"
GAME_FILE = "data/raw/steam_games.json.gz"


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


def summarize_distribution(name, counts):
    values = np.array(list(counts.values()), dtype=np.int64)

    if len(values) == 0:
        print(f"\n{name}: No data")
        return

    print(f"\n--- {name} Distribution ---")
    print(f"Count: {len(values):,}")
    print(f"Mean: {values.mean():.2f}")
    print(f"Median: {np.median(values):.2f}")
    print(f"Min: {values.min():,}")
    print(f"Max: {values.max():,}")

    for q in [10, 25, 50, 75, 90, 95, 99]:
        print(f"P{q}: {np.percentile(values, q):.2f}")


def audit_interactions():
    print("\n========== INTERACTION DETAIL ==========")

    positive_users = Counter()
    positive_games = Counter()

    total_records = 0
    positive_records = 0
    duplicate_pairs = 0

    for record in read_records(USER_FILE):
        user_id = record.get("user_id")

        if user_id is None:
            continue

        user_id = str(user_id)
        seen_games = set()

        for item in record.get("items", []):
            game_id = item.get("item_id")

            if game_id is None:
                continue

            game_id = str(game_id)
            total_records += 1

            if game_id in seen_games:
                duplicate_pairs += 1
            seen_games.add(game_id)

            playtime = float(
                item.get("playtime_forever", 0) or 0
            )

            if playtime > 0:
                positive_records += 1
                positive_users[user_id] += 1
                positive_games[game_id] += 1

    print(f"Total records: {total_records:,}")
    print(f"Positive records: {positive_records:,}")
    print(f"Duplicate user-game pairs: {duplicate_pairs:,}")
    print(f"Users with positive interactions: {len(positive_users):,}")
    print(f"Games with positive interactions: {len(positive_games):,}")

    summarize_distribution("User interactions", positive_users)
    summarize_distribution("Game interactions", positive_games)

    return positive_users, positive_games


def audit_metadata(positive_games):
    print("\n========== CONTENT COVERAGE ==========")

    metadata_ids = set()
    matched_tags = set()
    matched_genres = set()

    tag_examples = []
    tag_type_counts = Counter()
    description_fields = Counter()

    total_metadata = 0

    for record in read_records(GAME_FILE):
        total_metadata += 1

        game_id = record.get("id", record.get("item_id"))

        if game_id is None:
            continue

        game_id = str(game_id)
        metadata_ids.add(game_id)

        tags = record.get("tags")

        if tags is not None and tags != [] and tags != "":
            tag_type_counts[type(tags).__name__] += 1

            if game_id in positive_games:
                matched_tags.add(game_id)

            if len(tag_examples) < 5:
                tag_examples.append({
                    "game_id": game_id,
                    "tags": tags
                })

        genres = record.get("genres")

        if genres is not None and genres != [] and genres != "":
            if game_id in positive_games:
                matched_genres.add(game_id)

        for field in [
            "description",
            "short_description",
            "detailed_description",
            "about_the_game"
        ]:
            value = record.get(field)

            if value is not None and value != "" and value != []:
                description_fields[field] += 1

    positive_ids = set(positive_games)
    matched = positive_ids & metadata_ids
    unmatched = positive_ids - metadata_ids

    print(f"Total metadata records: {total_metadata:,}")
    print(f"Positive-interaction games: {len(positive_ids):,}")
    print(f"Matched positive games: {len(matched):,}")
    print(f"Unmatched positive games: {len(unmatched):,}")

    print(
        f"Positive-game metadata coverage: "
        f"{len(matched) / max(len(positive_ids), 1):.2%}"
    )

    print(
        f"Tags coverage among positive games: "
        f"{len(matched_tags) / max(len(positive_ids), 1):.2%}"
    )

    print(
        f"Genres coverage among positive games: "
        f"{len(matched_genres) / max(len(positive_ids), 1):.2%}"
    )

    print("\nTag value types:")
    for key, value in tag_type_counts.items():
        print(f"{key}: {value:,}")

    print("\nDescription field counts:")
    if description_fields:
        for key, value in description_fields.items():
            print(f"{key}: {value:,}")
    else:
        print("No non-empty description fields found.")

    print("\nExample game tags:")
    for example in tag_examples:
        print(json.dumps(example, ensure_ascii=False))

    print("\nFirst 20 unmatched positive game IDs:")
    print(sorted(unmatched)[:20])


if __name__ == "__main__":
    users, games = audit_interactions()
    audit_metadata(games)

    print("\n========== DETAILED AUDIT COMPLETED ==========")
