#!/usr/bin/env python3
"""Descriptive semantic-space audit for Protocol C cold items; no model training."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

N_ITEMS, DIM, SEED, PAIRS, TOPK = 10050, 384, 42, 100000, 10
BASE = Path("data/splits/cold_start_rebalanced")
CONT = Path("data/processed/content_embeddings")
OUT = Path("experiments/results/cold_start_comparison/diagnostics")

FILES = {
    "warm": BASE / "warm_items.csv",
    "val_partition": BASE / "cold_validation_items.csv",
    "test_partition": BASE / "cold_test_items.csv",
    "val_candidates": BASE / "cold_validation_candidates.csv",
    "test_candidates": BASE / "cold_test_candidates.csv",
    "embeddings": CONT / "game_embeddings.npy",
    "features": CONT / "content_features.csv",
}

def read_ids(path):
    df = pd.read_csv(path, low_memory=False)
    col = next((c for c in ["item_idx", "item_index", "item_id_idx",
                            "game_idx", "game_index"] if c in df), None)
    if col is None:
        raise ValueError(f"No item index column in {path}")
    x = pd.to_numeric(df[col], errors="coerce")
    if x.isna().any():
        raise ValueError(f"Invalid item IDs in {path}")
    ids = x.astype(np.int64).to_numpy()
    if not len(ids) or ids.min() < 0 or ids.max() >= N_ITEMS:
        raise ValueError(f"Empty/out-of-range IDs in {path}")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"Duplicate IDs in {path}")
    return np.sort(ids)

def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {k: float(v) for k, v in {
        "mean": np.mean(x), "std": np.std(x), "min": np.min(x),
        "p10": np.quantile(x, .10), "median": np.median(x),
        "p90": np.quantile(x, .90), "max": np.max(x)
    }.items()}

def pair_cos(x, rng):
    n = len(x)
    a = rng.integers(0, n, PAIRS)
    b = rng.integers(0, n, PAIRS)
    same = a == b
    while same.any():
        b[same] = rng.integers(0, n, int(same.sum()))
        same = a == b
    return np.sum(x[a] * x[b], axis=1)

def summarize(name, ids, vec, warm_vec, warm_centroid, rng):
    x = vec[ids]
    centroid = x.mean(0)
    centroid /= max(np.linalg.norm(centroid), 1e-12)
    sim = x @ warm_vec.T
    max_warm = sim.max(1)
    top10 = np.partition(sim, -min(TOPK, sim.shape[1]), axis=1)[:, -min(TOPK, sim.shape[1]):].mean(1)
    within = pair_cos(x, rng)
    item_df = pd.DataFrame({
        "split": name, "item_idx": ids,
        "max_cosine_to_warm_item": max_warm,
        "mean_top10_warm_similarity": top10,
        "cosine_to_warm_centroid": vec[ids] @ warm_centroid,
        "embedding_norm": np.linalg.norm(vec[ids], axis=1)
    })
    return {
        "candidate_items": int(len(ids)),
        "embedding_norm": stats(np.linalg.norm(x, axis=1)),
        "centroid_cosine_to_warm": float(centroid @ warm_centroid),
        "max_similarity_to_nearest_warm_item": stats(max_warm),
        "mean_top10_warm_similarity": stats(top10),
        "within_split_pairwise_cosine_sample": stats(within)
    }, item_df

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    missing = [str(p) for p in FILES.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    raw = np.array(np.load(FILES["embeddings"], mmap_mode="r"), dtype=np.float32, copy=True)
    features = pd.read_csv(FILES["features"], low_memory=False)
    if raw.shape != (N_ITEMS, DIM) or len(features) != N_ITEMS:
        raise ValueError("Embedding/feature dimensions do not match expected shape.")
    if not np.array_equal(pd.to_numeric(features.item_idx).to_numpy(), np.arange(N_ITEMS)):
        raise ValueError("Feature rows are not aligned to item_idx.")

    has = features.has_any_content.astype(bool).to_numpy()
    norms = np.linalg.norm(raw, axis=1)
    if not np.array_equal(has, norms > 1e-12):
        raise ValueError("Content flags disagree with embedding zero rows.")

    ids = {k: read_ids(v) for k, v in FILES.items() if k not in ["embeddings", "features"]}
    if np.intersect1d(ids["warm"], ids["val_partition"]).size or \
       np.intersect1d(ids["warm"], ids["test_partition"]).size or \
       np.intersect1d(ids["val_partition"], ids["test_partition"]).size:
        raise ValueError("Warm/validation/test item partitions overlap.")
    if not np.isin(ids["val_candidates"], ids["val_partition"]).all():
        raise ValueError("Validation candidates outside validation partition.")
    if not np.isin(ids["test_candidates"], ids["test_partition"]).all():
        raise ValueError("Test candidates outside test partition.")
    if not has[ids["val_candidates"]].all() or not has[ids["test_candidates"]].all():
        raise ValueError("Candidate catalog contains item without content.")

    vec = np.zeros_like(raw)
    valid = norms > 1e-12
    vec[valid] = raw[valid] / norms[valid, None]

    warm_eligible = ids["warm"][has[ids["warm"]]]
    warm_vec = vec[warm_eligible]
    warm_centroid = warm_vec.mean(0)
    warm_centroid /= max(np.linalg.norm(warm_centroid), 1e-12)

    rng = np.random.default_rng(SEED)
    val, val_df = summarize("validation", ids["val_candidates"], vec, warm_vec, warm_centroid, rng)
    test, test_df = summarize("test", ids["test_candidates"], vec, warm_vec, warm_centroid, rng)
    val_centroid = vec[ids["val_candidates"]].mean(0)
    test_centroid = vec[ids["test_candidates"]].mean(0)
    val_centroid /= max(np.linalg.norm(val_centroid), 1e-12)
    test_centroid /= max(np.linalg.norm(test_centroid), 1e-12)

    report = {
        "audit": "Cold Item Semantic Distribution Audit",
        "method": "Cosine geometry of fixed MiniLM embeddings; content-eligible cold candidates only.",
        "warm_partition_items": int(len(ids["warm"])),
        "warm_content_eligible_items": int(len(warm_eligible)),
        "validation_partition_items": int(len(ids["val_partition"])),
        "validation_candidates": int(len(ids["val_candidates"])),
        "test_partition_items": int(len(ids["test_partition"])),
        "test_candidates": int(len(ids["test_candidates"])),
        "validation_test_candidate_overlap": int(np.intersect1d(ids["val_candidates"], ids["test_candidates"]).size),
        "validation_test_centroid_cosine": float(val_centroid @ test_centroid),
        "validation": val, "test": test,
        "test_minus_validation": {
            "centroid_cosine_to_warm": test["centroid_cosine_to_warm"] - val["centroid_cosine_to_warm"],
            "mean_nearest_warm_similarity": test["max_similarity_to_nearest_warm_item"]["mean"] - val["max_similarity_to_nearest_warm_item"]["mean"],
            "mean_top10_warm_similarity": test["mean_top10_warm_similarity"]["mean"] - val["mean_top10_warm_similarity"]["mean"],
            "within_split_pairwise_cosine": test["within_split_pairwise_cosine_sample"]["mean"] - val["within_split_pairwise_cosine_sample"]["mean"]
        },
        "interpretation_note": "Descriptive semantic geometry only; does not establish a causal explanation for recommendation performance."
    }
    tmp = OUT / "semantic_distribution_summary.json.tmp"
    tmp.write_text(json.dumps(report, indent=4, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT / "semantic_distribution_summary.json")
    items = pd.concat([val_df, test_df], ignore_index=True)
    items.to_csv(OUT / "semantic_item_level.csv", index=False)
    print(json.dumps(report, indent=4, ensure_ascii=False))
    print("\nSaved:", OUT / "semantic_distribution_summary.json")
    print("Saved:", OUT / "semantic_item_level.csv")

if __name__ == "__main__":
    main()
