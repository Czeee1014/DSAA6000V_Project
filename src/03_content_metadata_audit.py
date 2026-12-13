
import gzip
import json
import ast
import math
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

INTERACTION_FILE = "data/raw/australian_users_items.json.gz"
ORIGINAL_META_FILE = "data/raw/steam_games.json.gz"

# 1. Download supplementary metadata
print("Downloading supplementary Steam metadata...")

parquet_path = hf_hub_download(
    repo_id="zjgeritz/steam-games-dataset",
    filename="data/train-00000-of-00001.parquet",
    repo_type="dataset",
    local_dir="data/raw/steam_extended"
)

print("Downloaded:", parquet_path)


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


def get_positive_game_ids():
    game_ids = set()

    for record in read_records(INTERACTION_FILE):
        for item in record.get("items", []):
            game_id = item.get("item_id")
            playtime = float(
                item.get("playtime_forever", 0) or 0
            )

            if game_id is not None and playtime > 0:
                game_ids.add(str(game_id))

    return game_ids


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


# 2. Load supplementary metadata
print("\nLoading supplementary metadata...")

df = pd.read_parquet(parquet_path)

required = [
    "appID",
    "detailed_description",
    "short_description",
    "tags",
    "genres"
]

print("Available columns:", df.columns.tolist())

missing_columns = [
    col for col in required if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["appID"] = df["appID"].astype(str).str.strip()

# 3. Identify positive-interaction games
print("\nReading positive interaction game IDs...")

positive_ids = get_positive_game_ids()

# 4. Match IDs
df = df.drop_duplicates(subset=["appID"], keep="first")

matched = df[df["appID"].isin(positive_ids)].copy()

matched["has_detailed_description"] = (
    matched["detailed_description"].apply(has_content)
)

matched["has_short_description"] = (
    matched["short_description"].apply(has_content)
)

matched["has_tags"] = matched["tags"].apply(has_content)
matched["has_genres"] = matched["genres"].apply(has_content)

# 5. Report coverage
print("\n========== SUPPLEMENTARY METADATA AUDIT ==========")

print(f"Positive games: {len(positive_ids):,}")
print(f"Supplementary metadata records: {len(df):,}")
print(f"Matched games: {len(matched):,}")

print(
    f"Matching coverage: "
    f"{len(matched) / len(positive_ids):.2%}"
)

for field in [
    "has_detailed_description",
    "has_short_description",
    "has_tags",
    "has_genres"
]:
    count = int(matched[field].sum())

    print(
        f"{field}: {count:,} "
        f"({count / max(len(positive_ids), 1):.2%})"
    )

# 6. Inspect missing games
unmatched_ids = positive_ids - set(matched["appID"])

print(f"\nUnmatched positive games: {len(unmatched_ids):,}")
print("First 20 unmatched IDs:", sorted(unmatched_ids)[:20])

# 7. Save audit results only
Path("data/processed").mkdir(parents=True, exist_ok=True)

matched.to_csv(
    "data/processed/supplementary_metadata_audit.csv",
    index=False
)

print("\nAudit results saved.")
print("========== AUDIT COMPLETED ==========")
