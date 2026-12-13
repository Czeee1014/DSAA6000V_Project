#!/usr/bin/env python3
"""
Build semantic game-content embeddings for the DSAA6000V project.

Input:
    data/processed/game_content_indexed.csv

Outputs:
    data/processed/content_embeddings/
        game_embeddings.npy          float32 [N_ITEMS, embedding_dim]
        game_ids.npy                 int64/string IDs in item_idx order
        content_features.csv         normalized content and coverage flags
        coverage_report.json         coverage and encoder metadata
        embedding_config.json        reproducibility configuration

Important:
- Rows are aligned by item_idx, not by input CSV order.
- Games with no usable content receive an all-zero embedding and are
  explicitly marked has_any_content=False.
- Missing fields are not converted into artificial text.
- The model is SentenceTransformer all-MiniLM-L6-v2 by default.
"""

import ast
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


# ============================================================
# 1. Configuration
# ============================================================

INPUT_FILE = Path("data/processed/game_content_indexed.csv")
OUTPUT_DIR = Path("data/processed/content_embeddings")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EXPECTED_ITEMS = 10050
EXPECTED_EMBEDDING_DIM = 384

BATCH_SIZE = 64
MAX_SEQ_LENGTH = 256
NORMALIZE_EMBEDDINGS = True

# Text is truncated by the encoder to MAX_SEQ_LENGTH.
# The combined text prioritizes structured metadata before description.
INCLUDE_GAME_NAME = True

# If True, fail rather than silently proceeding when expected item count differs.
STRICT_ITEM_COUNT = True

# If True, reuse existing outputs only when config and input hash match.
REUSE_VALID_OUTPUTS = False

SEED = 42


# ============================================================
# 2. Utilities
# ============================================================

def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def atomic_json_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    tmp.replace(path)


def atomic_csv_save(df, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def atomic_npy_save(array, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def first_existing_column(columns, candidates, required=False, label="field"):
    lower_to_original = {str(c).lower(): c for c in columns}

    for candidate in candidates:
        if candidate.lower() in lower_to_original:
            return lower_to_original[candidate.lower()]

    if required:
        raise ValueError(
            f"Cannot identify {label} column. "
            f"Tried {candidates}. Available columns: {list(columns)}"
        )

    return None


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if pd.isna(value) if np.isscalar(value) else False:
        return True
    return False


def normalize_scalar(value):
    if is_missing(value):
        return ""

    if isinstance(value, (list, tuple, set)):
        parts = [normalize_scalar(x) for x in value]
        return ", ".join(x for x in parts if x)

    if isinstance(value, dict):
        # Preserve key/value text if a field was stored as a JSON object.
        parts = []
        for key, val in value.items():
            val_text = normalize_scalar(val)
            if val_text:
                parts.append(f"{key}: {val_text}")
        return "; ".join(parts)

    text = str(value).strip()

    if text.lower() in {"", "nan", "none", "null", "[]", "{}"}:
        return ""

    return text


def parse_list_like(value):
    """
    Parse common CSV representations:
      ['Action', 'RPG']
      ["Action", "RPG"]
      Action, RPG
      Action; RPG
    """
    if is_missing(value):
        return []

    if isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        text = str(value).strip()

        if text.lower() in {"", "nan", "none", "null", "[]"}:
            return []

        raw_items = None

        try:
            parsed = json.loads(text)
            if isinstance(parsed, (list, tuple, set)):
                raw_items = list(parsed)
            elif isinstance(parsed, str):
                raw_items = [parsed]
        except Exception:
            pass

        if raw_items is None:
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple, set)):
                    raw_items = list(parsed)
                elif isinstance(parsed, str):
                    raw_items = [parsed]
            except Exception:
                pass

        if raw_items is None:
            # Metadata tags are normally arrays. For plain strings,
            # split on delimiters without splitting ordinary phrases.
            delimiter = ";" if ";" in text else ","
            raw_items = text.split(delimiter)

    cleaned = []
    seen = set()

    for item in raw_items:
        item_text = normalize_scalar(item)
        item_text = re.sub(r"\s+", " ", item_text).strip(" ,;")
        if item_text and item_text.lower() not in seen:
            cleaned.append(item_text)
            seen.add(item_text.lower())

    return cleaned


def normalize_description(value):
    text = normalize_scalar(value)
    if not text:
        return ""

    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"&amp;", "&", text, flags=re.IGNORECASE)
    text = re.sub(r"&quot;", '"', text, flags=re.IGNORECASE)
    text = re.sub(r"&#39;", "'", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def choose_device():
    if torch.cuda.is_available():
        device = "cuda"
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        device = "cpu"
        print("CUDA unavailable; using CPU.")
    return device


# ============================================================
# 3. Load and inspect content metadata
# ============================================================

def load_content():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input metadata not found: {INPUT_FILE}\n"
            "Expected the indexed game-content table created during preprocessing."
        )

    print_section("LOADING GAME CONTENT")
    print("Input:", INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, low_memory=False)

    print("Rows:", f"{len(df):,}")
    print("Columns:", list(df.columns))

    item_col = first_existing_column(
        df.columns,
        ["item_idx", "item_id_idx", "item_index"],
        required=True,
        label="continuous item index",
    )

    game_id_col = first_existing_column(
        df.columns,
        ["game_id", "appid", "app_id", "id", "steam_app_id"],
        required=False,
        label="Steam game ID",
    )

    name_col = first_existing_column(
        df.columns,
        ["app_name", "name", "title", "game_name"],
        required=False,
        label="game name",
    )

    tags_col = first_existing_column(
        df.columns,
        ["tags", "steam_tags", "tag"],
        required=False,
        label="tags",
    )

    genres_col = first_existing_column(
        df.columns,
        ["genres", "genre"],
        required=False,
        label="genres",
    )

    description_col = first_existing_column(
        df.columns,
        [
            "detailed_description",
            "description",
            "short_description",
            "game_description",
        ],
        required=False,
        label="description",
    )

    if tags_col is None and genres_col is None and description_col is None:
        raise ValueError(
            "No Tags, Genres or Description columns were found. "
            f"Available columns: {list(df.columns)}"
        )

    print("\nDetected columns:")
    print("item_idx:", item_col)
    print("game_id:", game_id_col)
    print("game_name:", name_col)
    print("tags:", tags_col)
    print("genres:", genres_col)
    print("description:", description_col)

    df[item_col] = pd.to_numeric(df[item_col], errors="coerce")

    if df[item_col].isna().any():
        raise ValueError("item_idx contains missing or non-numeric values.")

    df[item_col] = df[item_col].astype(np.int64)

    if df[item_col].duplicated().any():
        duplicates = int(df[item_col].duplicated().sum())
        raise ValueError(
            f"Duplicate item_idx values detected: {duplicates}. "
            "Resolve duplicate mappings before embedding."
        )

    if df[item_col].min() < 0:
        raise ValueError("Negative item_idx detected.")

    if df[item_col].max() >= EXPECTED_ITEMS:
        raise ValueError(
            f"item_idx max={df[item_col].max()} exceeds expected "
            f"range 0..{EXPECTED_ITEMS - 1}."
        )

    if STRICT_ITEM_COUNT and len(df) != EXPECTED_ITEMS:
        raise ValueError(
            f"Expected {EXPECTED_ITEMS} indexed game rows, found {len(df)}. "
            "Do not silently create a misaligned embedding matrix."
        )

    # Ensure one row per continuous item index, in exact index order.
    df = df.sort_values(item_col).reset_index(drop=True)

    expected_indices = np.arange(EXPECTED_ITEMS, dtype=np.int64)
    actual_indices = df[item_col].to_numpy(dtype=np.int64)

    if not np.array_equal(actual_indices, expected_indices):
        missing = sorted(set(expected_indices) - set(actual_indices))
        raise ValueError(
            "item_idx is not a complete 0..N_ITEMS-1 mapping. "
            f"Missing examples: {missing[:20]}"
        )

    # Preserve original game IDs as strings where possible.
    if game_id_col is not None:
        game_ids = df[game_id_col].fillna("").astype(str).to_numpy()
    else:
        game_ids = actual_indices.astype(str)

    records = []

    for row_idx, row in df.iterrows():
        name = normalize_scalar(row[name_col]) if name_col else ""
        tags = parse_list_like(row[tags_col]) if tags_col else []
        genres = parse_list_like(row[genres_col]) if genres_col else []
        description = (
            normalize_description(row[description_col])
            if description_col
            else ""
        )

        records.append({
            "item_idx": int(row[item_col]),
            "game_id": game_ids[row_idx],
            "game_name": name,
            "tags_text": ", ".join(tags),
            "genres_text": ", ".join(genres),
            "description_text": description,
            "has_tags": bool(tags),
            "has_genres": bool(genres),
            "has_description": bool(description),
        })

    features = pd.DataFrame(records)

    features["has_any_content"] = (
        features["has_tags"]
        | features["has_genres"]
        | features["has_description"]
    )

    return features, {
        "item_idx_column": str(item_col),
        "game_id_column": str(game_id_col) if game_id_col else None,
        "game_name_column": str(name_col) if name_col else None,
        "tags_column": str(tags_col) if tags_col else None,
        "genres_column": str(genres_col) if genres_col else None,
        "description_column": str(description_col) if description_col else None,
    }


# ============================================================
# 4. Construct encoder input text
# ============================================================

def build_encoder_text(features):
    texts = []

    for row in features.itertuples(index=False):
        sections = []

        if INCLUDE_GAME_NAME and row.game_name:
            sections.append(f"Game: {row.game_name}.")

        if row.genres_text:
            sections.append(f"Genres: {row.genres_text}.")

        if row.tags_text:
            sections.append(f"Tags: {row.tags_text}.")

        if row.description_text:
            sections.append(f"Description: {row.description_text}")

        texts.append(" ".join(sections).strip())

    return texts


# ============================================================
# 5. Sentence Transformer loading
# ============================================================

def load_encoder(device):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is not installed.\n"
            "Install it with:\n"
            "pip install -U sentence-transformers"
        ) from exc

    print_section("LOADING SENTENCE TRANSFORMER")
    print("Model:", MODEL_NAME)
    print("Device:", device)

    try:
        model = SentenceTransformer(MODEL_NAME, device=device)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {MODEL_NAME}. Check Cloud Studio network access "
            "or Hugging Face model availability. Original error: {exc}"
        ) from exc

    model.max_seq_length = MAX_SEQ_LENGTH

    embedding_dim = model.get_sentence_embedding_dimension()

    if embedding_dim != EXPECTED_EMBEDDING_DIM:
        raise ValueError(
            f"Unexpected embedding dimension {embedding_dim}; "
            f"expected {EXPECTED_EMBEDDING_DIM}."
        )

    print("Embedding dimension:", embedding_dim)
    print("Maximum sequence length:", model.max_seq_length)

    return model, embedding_dim


# ============================================================
# 6. Encode all games
# ============================================================

def encode_games(model, texts, device, embedding_dim):
    n = len(texts)

    embeddings = np.zeros(
        (n, embedding_dim),
        dtype=np.float32,
    )

    valid_indices = [
        idx for idx, text in enumerate(texts)
        if isinstance(text, str) and text.strip()
    ]

    print_section("ENCODING GAME CONTENT")
    print("Total games:", f"{n:,}")
    print("Games with usable text:", f"{len(valid_indices):,}")
    print("Games without usable text:", f"{n - len(valid_indices):,}")
    print("Batch size:", BATCH_SIZE)

    start_time = time.time()

    for start in range(0, len(valid_indices), BATCH_SIZE):
        batch_indices = valid_indices[start:start + BATCH_SIZE]
        batch_texts = [texts[i] for i in batch_indices]

        batch_embeddings = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=NORMALIZE_EMBEDDINGS,
            device=device,
        )

        batch_embeddings = np.asarray(
            batch_embeddings,
            dtype=np.float32,
        )

        if batch_embeddings.shape != (
            len(batch_indices),
            embedding_dim,
        ):
            raise ValueError(
                f"Unexpected batch embedding shape: {batch_embeddings.shape}"
            )

        if not np.isfinite(batch_embeddings).all():
            raise ValueError("NaN or Inf detected in generated embeddings.")

        embeddings[np.asarray(batch_indices)] = batch_embeddings

        done = min(start + BATCH_SIZE, len(valid_indices))
        elapsed = time.time() - start_time

        print(
            f"\rEncoded {done:,}/{len(valid_indices):,} "
            f"usable games | elapsed {elapsed:.1f}s",
            end="",
            flush=True,
        )

    print()

    # Rows without content intentionally remain zero vectors.
    if not np.isfinite(embeddings).all():
        raise ValueError("Final embedding matrix contains NaN or Inf.")

    norms = np.linalg.norm(embeddings, axis=1)
    has_vector = norms > 0

    print("Embedding matrix:", embeddings.shape)
    print("Non-zero embeddings:", int(has_vector.sum()))
    print("Zero embeddings:", int((~has_vector).sum()))
    print("Encoding time:", f"{time.time() - start_time:.2f}s")

    return embeddings


# ============================================================
# 7. Main
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = choose_device()

    features, detected_columns = load_content()
    texts = build_encoder_text(features)

    # Ensure the text matrix follows item_idx order.
    if not np.array_equal(
        features["item_idx"].to_numpy(),
        np.arange(EXPECTED_ITEMS),
    ):
        raise RuntimeError("Content feature rows are not aligned by item_idx.")

    print_section("CONTENT COVERAGE AUDIT")

    coverage = {}

    for field in ["has_tags", "has_genres", "has_description", "has_any_content"]:
        count = int(features[field].sum())
        coverage[field] = {
            "games": count,
            "percentage": round(count / len(features) * 100, 4),
        }
        print(
            f"{field}: {count:,}/{len(features):,} "
            f"({count / len(features) * 100:.2f}%)"
        )

    no_content = int((~features["has_any_content"]).sum())
    print("Games with no usable content:", no_content)

    # Content quality metadata for downstream analysis.
    features["encoder_text"] = texts
    features["encoder_text_chars"] = [len(x) for x in texts]
    features["has_encoder_text"] = [bool(x.strip()) for x in texts]

    model, embedding_dim = load_encoder(device)

    embeddings = encode_games(
        model,
        texts,
        device,
        embedding_dim,
    )

    game_ids = features["game_id"].astype(str).to_numpy()

    # --------------------------------------------------------
    # Save outputs atomically.
    # --------------------------------------------------------

    print_section("SAVING CONTENT EMBEDDINGS")

    embeddings_path = OUTPUT_DIR / "game_embeddings.npy"
    game_ids_path = OUTPUT_DIR / "game_ids.npy"
    features_path = OUTPUT_DIR / "content_features.csv"

    atomic_npy_save(embeddings, embeddings_path)
    atomic_npy_save(game_ids, game_ids_path)
    atomic_csv_save(features, features_path)

    input_hash = sha256_file(INPUT_FILE)

    config = {
        "input_file": str(INPUT_FILE),
        "input_sha256": input_hash,
        "output_dir": str(OUTPUT_DIR),
        "model_name": MODEL_NAME,
        "embedding_dimension": embedding_dim,
        "num_items": len(features),
        "item_index_column": detected_columns["item_idx_column"],
        "game_id_column": detected_columns["game_id_column"],
        "game_name_column": detected_columns["game_name_column"],
        "tags_column": detected_columns["tags_column"],
        "genres_column": detected_columns["genres_column"],
        "description_column": detected_columns["description_column"],
        "include_game_name": INCLUDE_GAME_NAME,
        "max_sequence_length": MAX_SEQ_LENGTH,
        "batch_size": BATCH_SIZE,
        "normalize_embeddings": NORMALIZE_EMBEDDINGS,
        "missing_content_policy": (
            "Zero vector for games without usable text; explicit coverage flags retained."
        ),
        "row_alignment": "row index equals continuous item_idx",
        "seed": SEED,
        "device": device,
        "coverage": coverage,
    }

    atomic_json_save(config, OUTPUT_DIR / "embedding_config.json")

    coverage_report = {
        "num_games": len(features),
        "num_games_with_any_content": int(features["has_any_content"].sum()),
        "num_games_without_any_content": no_content,
        "num_games_with_encoder_text": int(features["has_encoder_text"].sum()),
        "embedding_dimension": embedding_dim,
        "embedding_matrix_shape": list(embeddings.shape),
        "nonzero_embedding_rows": int(
            (np.linalg.norm(embeddings, axis=1) > 0).sum()
        ),
        "coverage": coverage,
        "input_sha256": input_hash,
        "model_name": MODEL_NAME,
    }

    atomic_json_save(
        coverage_report,
        OUTPUT_DIR / "coverage_report.json",
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    reloaded = np.load(embeddings_path, mmap_mode="r")
    reloaded_ids = np.load(game_ids_path, allow_pickle=True)

    if reloaded.shape != (EXPECTED_ITEMS, embedding_dim):
        raise RuntimeError("Saved embedding matrix has incorrect shape.")

    if len(reloaded_ids) != EXPECTED_ITEMS:
        raise RuntimeError("Saved game ID array has incorrect length.")

    if not np.isfinite(reloaded).all():
        raise RuntimeError("Saved embeddings contain NaN or Inf.")

    print_section("BUILD COMPLETED")

    print("Embedding file:", embeddings_path)
    print("Game ID file:", game_ids_path)
    print("Feature file:", features_path)
    print("Coverage report:", OUTPUT_DIR / "coverage_report.json")
    print("Config:", OUTPUT_DIR / "embedding_config.json")
    print("Embedding shape:", reloaded.shape)
    print("Embedding dtype:", reloaded.dtype)
    print("Row 0 corresponds to item_idx=0.")
    print("All saved outputs passed validation.")


if __name__ == "__main__":
    main()
