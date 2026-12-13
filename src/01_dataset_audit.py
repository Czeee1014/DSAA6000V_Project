
import gzip
import ast
import json
from collections import Counter

USER_FILE = "data/raw/australian_users_items.json.gz"
GAME_FILE = "data/raw/steam_games.json.gz"


def read_records(path):
    """Read one Python-dict/JSON record per line from a gzipped file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                yield ast.literal_eval(line)


def audit_interactions():
    print("\n========== USER-ITEM INTERACTION AUDIT ==========")

    users = set()
    games = set()

    user_counts = Counter()
    game_counts = Counter()

    total_records = 0
    positive_records = 0
    zero_playtime_records = 0

    for record in read_records(USER_FILE):
        user_id = record.get("user_id")

        if user_id is None:
            continue

        users.add(str(user_id))

        for item in record.get("items", []):
            game_id = item.get("item_id")

            if game_id is None:
                continue

            playtime = float(item.get("playtime_forever", 0) or 0)

            total_records += 1
            games.add(str(game_id))

            if playtime > 0:
                positive_records += 1
                user_counts[str(user_id)] += 1
                game_counts[str(game_id)] += 1
            else:
                zero_playtime_records += 1

    print(f"Unique users: {len(users):,}")
    print(f"Unique games: {len(games):,}")
    print(f"Total ownership records: {total_records:,}")
    print(f"Positive playtime records: {positive_records:,}")
    print(f"Zero playtime records: {zero_playtime_records:,}")

    print("\n--- User statistics (positive playtime) ---")
    print(f"Users with positive interactions: {len(user_counts):,}")
    print(f"Average interactions per user: "
          f"{sum(user_counts.values()) / max(len(user_counts), 1):.2f}")

    print("\n--- Game statistics (positive playtime) ---")
    print(f"Games with positive interactions: {len(game_counts):,}")
    print(f"Average interactions per game: "
          f"{sum(game_counts.values()) / max(len(game_counts), 1):.2f}")

    print("\nTop 10 most played games:")
    for game_id, count in game_counts.most_common(10):
        print(f"Game {game_id}: {count:,}")

    return games


def audit_metadata(interaction_games):
    print("\n========== GAME METADATA AUDIT ==========")

    total_games = 0
    metadata_games = set()

    field_counts = Counter()
    sample_record = None

    for record in read_records(GAME_FILE):
        total_games += 1

        if sample_record is None:
            sample_record = record

        game_id = record.get("id", record.get("item_id"))

        if game_id is not None:
            metadata_games.add(str(game_id))

        for field in [
            "app_name",
            "title",
            "name",
            "genres",
            "Genres",
            "tags",
            "Tags",
            "description",
            "short_description",
            "detailed_description",
            "about_the_game"
        ]:
            value = record.get(field)

            if value is not None and value != "" and value != []:
                field_counts[field] += 1

    print(f"Total metadata records: {total_games:,}")
    print(f"Unique metadata game IDs: {len(metadata_games):,}")

    print("\n--- Metadata field coverage ---")

    for field, count in field_counts.most_common():
        print(f"{field}: {count:,} ({count / max(total_games, 1):.2%})")

    print("\n--- Game ID matching ---")

    matched = interaction_games & metadata_games

    print(f"Games in interaction data: {len(interaction_games):,}")
    print(f"Games in metadata: {len(metadata_games):,}")
    print(f"Matched games: {len(matched):,}")
    print(f"Interaction metadata coverage: "
          f"{len(matched) / max(len(interaction_games), 1):.2%}")

    print("\n--- Example metadata record ---")

    if sample_record:
        print(json.dumps(sample_record, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    interaction_games = audit_interactions()
    audit_metadata(interaction_games)

    print("\n========== AUDIT COMPLETED ==========")
