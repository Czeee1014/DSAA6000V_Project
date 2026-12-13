
import gzip
import json
import ast
import math
import pandas as pd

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


def valid_content(value):
    if value is None:
        return False

    if isinstance(value, float) and math.isnan(value):
        return False

    if isinstance(value, str):
        return bool(value.strip())

    if isinstance(value, (list, dict)):
        return len(value) > 0

    return True


def get_positive_games():
    games = set()

    for record in read_records(USER_FILE):
        for item in record.get("items", []):
            game_id = item.get("item_id")
            playtime = float(
                item.get("playtime_forever", 0) or 0
            )

            if game_id is not None and playtime > 0:
                games.add(str(game_id).strip())

    return games


def get_original_metadata():
    metadata = {}

    for record in read_records(ORIGINAL_META_FILE):
        game_id = record.get("id", record.get("item_id"))

        if game_id is None:
            continue

        game_id = str(game_id).strip()

        metadata[game_id] = {
            "tags": valid_content(record.get("tags")),
            "genres": valid_content(record.get("genres"))
        }

    return metadata


def get_supplementary_metadata():
    df = pd.read_parquet(SUPPLEMENTARY_FILE)

    df["appID"] = df["appID"].astype(str).str.strip()
    df = df.drop_duplicates(subset=["appID"], keep="first")

    metadata = {}

    for _, row in df.iterrows():
        game_id = row["appID"]

        metadata[game_id] = {
            "tags": valid_content(row.get("tags")),
            "genres": valid_content(row.get("genres")),
            "detailed_description": valid_content(
                row.get("detailed_description")
            ),
            "short_description": valid_content(
                row.get("short_description")
            )
        }

    return metadata


def report(name, count, total):
    percentage = count / total * 100 if total else 0
    print(f"{name}: {count:,} ({percentage:.2f}%)")


if __name__ == "__main__":

    print("Loading positive-interaction games...")
    positive_games = get_positive_games()

    print("Loading original metadata...")
    original = get_original_metadata()

    print("Loading supplementary metadata...")
    supplementary = get_supplementary_metadata()

    original_ids = set(original)
    supplementary_ids = set(supplementary)

    original_matched = positive_games & original_ids
    supplementary_matched = positive_games & supplementary_ids

    intersection = original_matched & supplementary_matched
    union = original_matched | supplementary_matched

    print("\n========== SOURCE OVERLAP ==========")

    print(f"Positive games: {len(positive_games):,}")
    print(f"Original metadata IDs: {len(original_ids):,}")
    print(f"Supplementary metadata IDs: {len(supplementary_ids):,}")

    report("Original matched games",
           len(original_matched), len(positive_games))

    report("Supplementary matched games",
           len(supplementary_matched), len(positive_games))

    report("Games matched by BOTH sources",
           len(intersection), len(positive_games))

    report("Games matched by EITHER source",
           len(union), len(positive_games))

    print("\n========== COMPLEMENTARY COVERAGE ==========")

    original_only = original_matched - supplementary_ids
    supplementary_only = supplementary_matched - original_ids
    neither = positive_games - union

    report("Original-only games",
           len(original_only), len(positive_games))

    report("Supplementary-only games",
           len(supplementary_only), len(positive_games))

    report("Games missing from BOTH",
           len(neither), len(positive_games))

    print("\n========== COMBINED CONTENT COVERAGE ==========")

    combined_tags = set()
    combined_genres = set()
    detailed_description = set()
    short_description = set()

    for game_id in positive_games:

        old = original.get(game_id, {})
        new = supplementary.get(game_id, {})

        if old.get("tags") or new.get("tags"):
            combined_tags.add(game_id)

        if old.get("genres") or new.get("genres"):
            combined_genres.add(game_id)

        if new.get("detailed_description"):
            detailed_description.add(game_id)

        if new.get("short_description"):
            short_description.add(game_id)

    report("Combined Tags coverage",
           len(combined_tags), len(positive_games))

    report("Combined Genres coverage",
           len(combined_genres), len(positive_games))

    report("Detailed Description coverage",
           len(detailed_description), len(positive_games))

    report("Short Description coverage",
           len(short_description), len(positive_games))

    print("\n========== FINAL SUMMARY ==========")

    print(f"Total positive games: {len(positive_games):,}")
    print(f"Combined metadata coverage: {len(union):,}")
    print(f"Games with any Tags: {len(combined_tags):,}")
    print(f"Games with detailed descriptions: "
          f"{len(detailed_description):,}")
    print(f"Games missing both metadata sources: {len(neither):,}")

    print("\nFirst 30 games missing from both sources:")
    print(sorted(neither)[:30])

    print("\n========== AUDIT COMPLETED ==========")
