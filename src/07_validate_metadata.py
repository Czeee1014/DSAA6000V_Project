
import ast
import pandas as pd


# ============================================================
# 1. Configuration
# ============================================================

FILE = "data/processed/game_content.csv"

REQUIRED_COLUMNS = [
    "game_id",
    "game_name",
    "tags",
    "genres",
    "description",
    "has_name",
    "has_tags",
    "has_genres",
    "has_description",
    "name_source",
    "tags_source",
    "genres_source",
    "description_source"
]


# ============================================================
# 2. Independent Content Validation
# ============================================================

def is_valid_text(value):
    """
    Independently determine whether a metadata value
    contains meaningful content.
    """

    if pd.isna(value):
        return False

    value = str(value).strip()

    if not value:
        return False

    if value.lower() in {
        "nan",
        "none",
        "null",
        "nil"
    }:
        return False

    # Detect serialized empty lists/dictionaries.
    if value.startswith(("[", "{")):

        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, dict)):
                return len(parsed) > 0

        except (ValueError, SyntaxError):
            pass

    return True


# ============================================================
# 3. Load and Check CSV
# ============================================================

def load_metadata():

    print("Loading final metadata CSV...")

    df = pd.read_csv(
        FILE,
        dtype={"game_id": str}
    )

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


# ============================================================
# 4. Basic Integrity Checks
# ============================================================

def validate_basic_integrity(df):

    print("\n========== BASIC INTEGRITY ==========")

    print(f"Total records: {len(df):,}")

    unique_ids = df["game_id"].nunique()

    duplicate_ids = df["game_id"].duplicated().sum()

    missing_ids = df["game_id"].isna().sum()

    print(f"Unique game IDs: {unique_ids:,}")

    print(f"Duplicate IDs: {duplicate_ids:,}")

    print(f"Missing IDs: {missing_ids:,}")

    assert duplicate_ids == 0, "Duplicate game IDs found."

    assert missing_ids == 0, "Missing game IDs found."

    assert len(df) == 10050, (
        f"Expected 10050 records, got {len(df)}"
    )


# ============================================================
# 5. Content Quality Checks
# ============================================================

def validate_content(df):

    print("\n========== CONTENT VALIDATION ==========")

    content_fields = [
        "game_name",
        "tags",
        "genres",
        "description"
    ]

    for field in content_fields:

        valid = df[field].apply(is_valid_text)

        recorded = df["has_" + field.replace(
            "game_name", "name"
        )].astype(bool)

        mismatches = (valid != recorded).sum()

        print(f"\n{field}:")

        print(f"Valid records: {valid.sum():,}")

        print(f"Missing records: {(~valid).sum():,}")

        print(f"Flag mismatches: {mismatches:,}")

        assert mismatches == 0, (
            f"{field} flag mismatch detected."
        )

        # Invalid serialized placeholders.
        placeholders = (
            df[field]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin([
                "[]",
                "{}",
                "nan",
                "none",
                "null",
                "nil"
            ])
        )

        print(
            f"Invalid placeholders: {placeholders.sum():,}"
        )

        assert placeholders.sum() == 0, (
            f"Invalid placeholders found in {field}."
        )


# ============================================================
# 6. Metadata Source Validation
# ============================================================

def validate_sources(df):

    print("\n========== SOURCE VALIDATION ==========")

    source_rules = {

        "tags_source": {
            "UCSD",
            "Supplementary",
            "Missing"
        },

        "genres_source": {
            "UCSD",
            "Supplementary",
            "Missing"
        },

        "description_source": {
            "Supplementary_Detailed",
            "Supplementary_Short",
            "Missing"
        },

        "name_source": {
            "UCSD",
            "Supplementary",
            "Missing"
        }
    }

    for field, allowed in source_rules.items():

        print(f"\n{field}:")

        print(
            df[field]
            .value_counts(dropna=False)
            .to_string()
        )

        invalid = set(df[field].dropna().unique()) - allowed

        assert not invalid, (
            f"Unexpected source labels in {field}: {invalid}"
        )

    # Check source/content consistency.
    for field in [
        "tags",
        "genres",
        "description",
        "game_name"
    ]:

        source_field = {
            "tags": "tags_source",
            "genres": "genres_source",
            "description": "description_source",
            "game_name": "name_source"
        }[field]

        valid = df[field].apply(is_valid_text)

        missing_source = df[source_field] == "Missing"

        mismatch = (valid != ~missing_source).sum()

        print(
            f"{field} source consistency mismatches: {mismatch}"
        )

        assert mismatch == 0, (
            f"Source/content inconsistency in {field}"
        )


# ============================================================
# 7. Final Coverage Report
# ============================================================

def print_final_report(df):

    print("\n========== FINAL COVERAGE REPORT ==========")

    total = len(df)

    for field in [
        "has_name",
        "has_tags",
        "has_genres",
        "has_description"
    ]:

        count = int(df[field].astype(bool).sum())

        percentage = count / total * 100

        print(
            f"{field}: {count:,} "
            f"({percentage:.2f}%)"
        )

    print("\nExpected corrected coverage:")

    print("Tags: approximately 84.77%")

    print("Genres: approximately 87.26%")

    print("Description: approximately 79.12%")


# ============================================================
# 8. Main
# ============================================================

if __name__ == "__main__":

    df = load_metadata()

    validate_basic_integrity(df)

    validate_content(df)

    validate_sources(df)

    print_final_report(df)

    print("\n========== ALL VALIDATIONS PASSED ==========")
