
import gzip
import json
import ast
import math
from pathlib import Path

import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

USER_FILE = "data/raw/australian_users_items.json.gz"

ORIGINAL_META_FILE = "data/raw/steam_games.json.gz"

SUPPLEMENTARY_FILE = (
    "data/raw/steam_extended/data/train-00000-of-00001.parquet"
)

OUTPUT_FILE = "data/processed/game_content.csv"


# ============================================================
# 2. General Utility Functions
# ============================================================

def read_records(path):
    """
    Read line-delimited JSON or Python dictionary records
    from a gzipped file.
    """

    with gzip.open(path, "rt", encoding="utf-8") as f:

        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                yield json.loads(line)

            except json.JSONDecodeError:
                yield ast.literal_eval(line)


def clean_id(value):
    """
    Normalize Steam App IDs.
    """

    if value is None:
        return None

    if isinstance(value, float) and math.isnan(value):
        return None

    value = str(value).strip()

    if not value:
        return None

    return value



def normalize_text(value):
    """Normalize metadata values, including NumPy arrays."""

    if value is None:
        return ""

    if isinstance(value, float) and math.isnan(value):
        return ""

    # Handle NumPy arrays and similar array objects.
    if hasattr(value, "tolist") and not isinstance(
        value, (str, bytes)
    ):
        return normalize_text(value.tolist())

    if isinstance(value, str):
        value = value.strip()

        if not value:
            return ""

        # Parse serialized lists and dictionaries.
        if value.startswith(("[", "{")):
            try:
                parsed = ast.literal_eval(value)

                if isinstance(parsed, (list, dict)):
                    return normalize_text(parsed)

            except (ValueError, SyntaxError):
                pass

        if value.lower() in {
            "nan", "none", "null", "nil"
        }:
            return ""

        return value

    if isinstance(value, (list, tuple, set)):
        parts = [
            normalize_text(item)
            for item in value
        ]

        return ", ".join(
            item for item in parts if item
        )

    if isinstance(value, dict):
        parts = []

        for key, item in value.items():
            text = normalize_text(item)

            if text:
                parts.append(f"{key}: {text}")

        return "; ".join(parts)

    return str(value).strip()



def choose(primary, secondary):

    primary = normalize_text(primary)
    secondary = normalize_text(secondary)

    if primary:
        return primary, "UCSD"

    if secondary:
        return secondary, "Supplementary"

    return "", "Missing"



# ============================================================
# 3. Load Positive-Interaction Game IDs
# ============================================================

def load_positive_game_ids():

    print("Loading positive-interaction game IDs...")

    game_ids = set()

    for record in read_records(USER_FILE):

        for item in record.get("items", []):

            game_id = clean_id(item.get("item_id"))

            playtime = float(
                item.get("playtime_forever", 0) or 0
            )

            if game_id and playtime > 0:
                game_ids.add(game_id)

    print(f"Positive-interaction games: {len(game_ids):,}")

    return game_ids


# ============================================================
# 4. Load Original UCSD Metadata
# ============================================================

def load_original_metadata():

    print("Loading original metadata...")

    metadata = {}

    for record in read_records(ORIGINAL_META_FILE):

        game_id = clean_id(
            record.get("id", record.get("item_id"))
        )

        if not game_id:
            continue

        metadata[game_id] = {

            "name": normalize_text(
                record.get("app_name") or record.get("title")
            ),

            "tags": normalize_text(
                record.get("tags")
            ),

            "genres": normalize_text(
                record.get("genres")
            )
        }

    print(f"Original metadata records: {len(metadata):,}")

    return metadata


# ============================================================
# 5. Load Supplementary Metadata
# ============================================================

def load_supplementary_metadata():

    print("Loading supplementary metadata...")

    df = pd.read_parquet(SUPPLEMENTARY_FILE)

    if "appID" not in df.columns:
        raise ValueError("Supplementary metadata lacks appID.")

    df["appID"] = df["appID"].apply(clean_id)

    df = df.dropna(subset=["appID"])

    duplicate_count = df["appID"].duplicated().sum()

    print(f"Supplementary duplicate IDs: {duplicate_count:,}")

    df = df.drop_duplicates(
        subset=["appID"],
        keep="first"
    )

    metadata = {}

    for _, row in df.iterrows():

        game_id = row["appID"]

        metadata[game_id] = {

            "name": normalize_text(
                row.get("name")
            ),

            "tags": normalize_text(
                row.get("tags")
            ),

            "genres": normalize_text(
                row.get("genres")
            ),

            "detailed_description": normalize_text(
                row.get("detailed_description")
            ),

            "short_description": normalize_text(
                row.get("short_description")
            )
        }

    print(f"Supplementary metadata records: {len(metadata):,}")

    return metadata


# ============================================================
# 6. Build Unified Metadata
# ============================================================

def build_final_metadata(
    positive_games,
    original,
    supplementary
):

    print("\nBuilding unified metadata...")

    rows = []

    for game_id in sorted(positive_games):

        old = original.get(game_id, {})
        new = supplementary.get(game_id, {})

        # Game name
        name, name_source = choose(
            old.get("name", ""),
            new.get("name", "")
        )

        # Tags
        tags, tags_source = choose(
            old.get("tags", ""),
            new.get("tags", "")
        )

        # Genres
        genres, genres_source = choose(
            old.get("genres", ""),
            new.get("genres", "")
        )

        # Description
        if new.get("detailed_description"):

            description = new["detailed_description"]

            description_source = "Supplementary_Detailed"

        elif new.get("short_description"):

            description = new["short_description"]

            description_source = "Supplementary_Short"

        else:

            description = ""

            description_source = "Missing"

        rows.append({

            "game_id": game_id,

            "game_name": name,

            "tags": tags,

            "genres": genres,

            "description": description,

            "has_name": bool(name),

            "has_tags": bool(tags),

            "has_genres": bool(genres),

            "has_description": bool(description),

            "name_source": name_source,

            "tags_source": tags_source,

            "genres_source": genres_source,

            "description_source": description_source
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. Generate Summary
# ============================================================

def print_summary(df):

    print("\n========== FINAL METADATA SUMMARY ==========")

    total = len(df)

    print(f"Total games: {total:,}")

    for field in [
        "has_name",
        "has_tags",
        "has_genres",
        "has_description"
    ]:

        count = int(df[field].sum())

        percentage = count / total * 100 if total else 0

        print(
            f"{field}: {count:,} ({percentage:.2f}%)"
        )

    print("\nMetadata sources:")

    for field in [
        "tags_source",
        "genres_source",
        "description_source"
    ]:

        print(f"\n{field}:")

        print(
            df[field]
            .value_counts(dropna=False)
            .to_string()
        )

    print("\nExample records:")

    print(
        df[
            [
                "game_id",
                "game_name",
                "tags",
                "description",
                "has_tags",
                "has_description"
            ]
        ]
        .head(5)
        .to_string(index=False)
    )


# ============================================================
# 8. Main
# ============================================================

if __name__ == "__main__":

    # Check input files.
    required_files = [
        USER_FILE,
        ORIGINAL_META_FILE,
        SUPPLEMENTARY_FILE
    ]

    for file_path in required_files:

        if not Path(file_path).exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load data.
    positive_games = load_positive_game_ids()

    original = load_original_metadata()

    supplementary = load_supplementary_metadata()

    # Build unified metadata.
    result = build_final_metadata(
        positive_games,
        original,
        supplementary
    )

    # Basic integrity checks.
    if result["game_id"].duplicated().any():
        raise ValueError("Duplicate game IDs detected.")

    if len(result) != len(positive_games):
        raise ValueError("Unexpected number of output records.")

    # Save.
    Path(OUTPUT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    # Print summary.
    print_summary(result)

    print(f"\nSaved to: {OUTPUT_FILE}")

    print("\n========== BUILD COMPLETED ==========")
