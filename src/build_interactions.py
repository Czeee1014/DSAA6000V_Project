import gzip
import json
import ast
import csv
from pathlib import Path

from collections import Counter



INPUT_FILE = "data/raw/australian_users_items.json.gz"

OUTPUT_FILE = "data/processed/interactions.csv"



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



def build_interactions():

    print("Loading raw Steam interactions...")

    output_path = Path(OUTPUT_FILE)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    total_records = 0
    positive_records = 0
    zero_records = 0
    missing_records = 0

    users = set()
    games = set()

    total_playtime = 0.0

    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as output:

        writer = csv.writer(output)

        writer.writerow([
            "user_id",
            "game_id",
            "playtime_forever"
        ])

        for record in read_records(INPUT_FILE):

            user_id = record.get("user_id")

            if user_id is None:
                continue

            user_id = str(user_id).strip()

            if not user_id:
                continue

            for item in record.get("items", []):

                total_records += 1

                game_id = item.get("item_id")

                if game_id is None:

                    missing_records += 1

                    continue

                game_id = str(game_id).strip()

                if not game_id:

                    missing_records += 1

                    continue

                playtime = float(
                    item.get("playtime_forever", 0) or 0
                )

                if playtime <= 0:

                    zero_records += 1

                    continue

                writer.writerow([
                    user_id,
                    game_id,
                    playtime
                ])

                positive_records += 1

                users.add(user_id)
                games.add(game_id)

                total_playtime += playtime

                if positive_records % 500000 == 0:

                    print(
                        f"Processed {positive_records:,} "
                        f"positive interactions..."
                    )


    print("\n========== INTERACTION DATA SUMMARY ==========")

    print(f"Total raw records: {total_records:,}")

    print(f"Positive interactions: {positive_records:,}")

    print(f"Zero-playtime records: {zero_records:,}")

    print(f"Missing game IDs: {missing_records:,}")

    print(f"Unique users: {len(users):,}")

    print(f"Unique games: {len(games):,}")

    print(
        f"Average playtime: "
        f"{total_playtime / max(positive_records, 1):.2f} minutes"
    )

    print(f"\nSaved to: {OUTPUT_FILE}")

    print("\n========== BUILD COMPLETED ==========")



if __name__ == "__main__":

    if not Path(INPUT_FILE).exists():

        raise FileNotFoundError(INPUT_FILE)

    build_interactions()
