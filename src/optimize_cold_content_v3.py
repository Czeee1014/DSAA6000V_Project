import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sparse


ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data/splits/cold_start_rebalanced"
CONTENT = ROOT / "data/processed/content_embeddings/game_embeddings.npy"
TRAIN = SPLIT / "warm_train.csv"
CANDIDATES = SPLIT / "cold_validation_candidates.csv"
TARGETS = SPLIT / "cold_validation_interactions_content.csv"
K_NEIGHBORS = 128
KERNEL_SCALE = 12.0
PRIOR_BLEND = 0.20
BATCH_SIZE = 512
WARM_HOLDOUT_SEED = 6042
WARM_HOLDOUT_SIZE = 890
PROJECTED_WEIGHTS = (0.25, 0.50)


def unit_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def fit_content_views(content, warm_available):
    warm_content = content[warm_available].astype(np.float64)
    mean = warm_content.mean(axis=0)
    centered_warm = warm_content - mean
    covariance = centered_warm.T @ centered_warm / len(warm_content)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    ridge = 0.10 * eigenvalues.mean()
    regularized = np.maximum(eigenvalues, 0) + ridge
    centered = content - mean.astype(np.float32)
    has_content = np.linalg.norm(content, axis=1) > 1e-12
    centered[~has_content] = 0

    views = {"raw": content, "centered": unit_rows(centered)}
    coordinates = centered @ eigenvectors.astype(np.float32)
    for strength in (0.25, 0.50):
        whitening = (regularized / regularized.mean()) ** (-strength)
        views[f"whiten_{strength:.2f}"] = unit_rows(coordinates * whitening.astype(np.float32))
    return views


def evaluate_scores(scores, relevance):
    if scores.shape != relevance.shape or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and match the relevance matrix")
    ks = (10, 20)
    discounts = 1 / np.log2(np.arange(2, max(ks) + 2))
    ideal_dcg = discounts.cumsum()
    total = np.zeros(4)
    exposure = np.zeros(relevance.shape[1], dtype=np.int64)
    n_relevant = relevance.sum(axis=1)
    if np.any(n_relevant == 0):
        raise ValueError("Every validation user must have at least one positive target")

    for start in range(0, len(scores), BATCH_SIZE):
        batch = slice(start, start + BATCH_SIZE)
        rankings = np.argsort(-scores[batch], axis=1, kind="stable")[:, : max(ks)]
        exposure += np.bincount(rankings.ravel(), minlength=relevance.shape[1])
        hits = np.take_along_axis(relevance[batch], rankings, axis=1)
        for offset, k in enumerate(ks):
            at_k = hits[:, :k]
            recall = at_k.sum(axis=1) / n_relevant[batch]
            ndcg = (at_k * discounts[: at_k.shape[1]]).sum(axis=1) / ideal_dcg[np.minimum(k, n_relevant[batch]) - 1]
            total[offset * 2 : offset * 2 + 2] += recall.sum(), ndcg.sum()

    values = dict(zip(("Recall@10", "NDCG@10", "Recall@20", "NDCG@20"), (total / len(scores)).tolist()))
    values["coverage@20"] = int(np.count_nonzero(exposure))
    values["top_10_item_exposure_share"] = float(np.sort(exposure)[-10:].sum() / exposure.sum())
    return values


def nearest_warm_game_weights(
    view, warm_items, candidates, *, neighbors=K_NEIGHBORS, kernel_scale=KERNEL_SCALE
):
    if len(warm_items) == 0 or neighbors < 1 or kernel_scale <= 0:
        raise ValueError("Content-kNN requires warm items, a positive neighbor count and kernel scale")
    similarities = view[warm_items] @ view[candidates].T
    k = min(neighbors, len(warm_items))
    top_rows = np.argpartition(similarities, -k, axis=0)[-k:]
    top_sims = np.take_along_axis(similarities, top_rows, axis=0)
    weights = np.exp(kernel_scale * (np.minimum(top_sims, 1) - 1))
    return sparse.csr_matrix(
        (weights.ravel(), (top_rows.ravel(), np.tile(np.arange(len(candidates)), k))),
        shape=similarities.shape,
    )


def row_standardize(scores):
    return (scores - scores.mean(axis=1, keepdims=True)) / np.maximum(
        scores.std(axis=1, keepdims=True), 1e-6
    )


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_warm_games(train, has_content):
    warm_content_items = np.unique(train.loc[has_content[train.item_idx], "item_idx"])
    rng = np.random.default_rng(WARM_HOLDOUT_SEED)
    heldout = np.sort(rng.choice(warm_content_items, size=WARM_HOLDOUT_SIZE, replace=False))
    target_mask = train.item_idx.isin(heldout)
    reduced_train = train.loc[~target_mask]
    targets = train.loc[target_mask & train.user_idx.isin(reduced_train.user_idx.unique())]
    return reduced_train, heldout, targets


def score_graph_checkpoint(
    run_id, content, users, candidates, *, checkpoint_path=None, train_path=TRAIN, graph_path=None
):
    import torch

    path = checkpoint_path if checkpoint_path is not None else ROOT / "experiments/v3/runs" / run_id / "best_model.pt"
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Expected an archived V3 ZIP checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["model_state_dict"]
    if not np.array_equal(state["content"].numpy(), content):
        raise ValueError("V3 checkpoint content differs from the current embeddings")
    if state["warm_mask"][candidates].any():
        raise ValueError("A cold candidate has an active graph ID embedding")

    reference_path = ROOT / "src/train_personalized_fusion_v2_3_controlled.py"
    spec = importlib.util.spec_from_file_location("fusion_v23_reference", reference_path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    if graph_path is None:
        graph_path = ROOT / reference.GRAPH_FILE
    for input_path in (train_path, graph_path):
        relative = input_path.relative_to(ROOT).as_posix()
        if checkpoint["config"]["data_sha256"].get(relative) != file_sha256(input_path):
            raise ValueError(f"V3 checkpoint input has changed: {relative}")

    torch.set_num_threads(4)
    model = reference.CalibratedPersonalizedFusionLightGCN(
        state["content"], state["content_mask"], state["warm_mask"],
        state["user_profiles"], state["history_features"], state["profile_valid"],
    )
    model.load_state_dict(state)
    model.eval()
    adjacency = reference.make_adjacency(graph_path, torch.device("cpu"))
    cold_nodes = torch.zeros(adjacency.shape[0], dtype=torch.bool)
    cold_nodes[len(state["user_embedding.weight"]) + candidates] = True
    if cold_nodes[adjacency.indices()].any():
        raise ValueError("A cold candidate has a training graph edge")
    with torch.inference_mode():
        user_embeddings, item_embeddings = model.propagate(adjacency)
        return (user_embeddings[users] @ item_embeddings[candidates].T).numpy(), checkpoint["epoch"]


def main():
    parser = argparse.ArgumentParser(description='Compare warm-only content scores on the existing eligible-cold validation set.')
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--warm-holdout",
        action="store_true",
        help="Validate centroid variants on a disjoint 890-game holdout within the warm partition",
    )
    parser.add_argument(
        "--fusion-from", help="Compare fixed fusion with a completed V3 run on archived cold validation"
    )
    args = parser.parse_args()
    for run_id in (args.run_id, args.fusion_from):
        if run_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
            parser.error("run ID must be a single safe directory name")
    if args.warm_holdout and args.fusion_from:
        parser.error("A V3 checkpoint was trained on the warm holdout and cannot be evaluated there")
    output = ROOT / "experiments/v3/runs" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()

    content = np.load(CONTENT).astype(np.float32, copy=False)
    train = pd.read_csv(TRAIN, usecols=["user_idx", "item_idx"])
    has_content = np.linalg.norm(content, axis=1) > 1e-12
    if args.warm_holdout:
        train, candidates, targets = split_warm_games(train, has_content)
    else:
        candidates = np.sort(pd.read_csv(CANDIDATES, usecols=["item_idx"]).item_idx.to_numpy())
        targets = pd.read_csv(TARGETS, usecols=["user_idx", "item_idx"])
    warm_items, frequencies = np.unique(train.item_idx.to_numpy(), return_counts=True)
    warm_available = warm_items[has_content[warm_items]]
    views = fit_content_views(content, warm_available)

    users = np.sort(targets.user_idx.unique())
    if len(candidates) != len(np.unique(candidates)) or np.intersect1d(warm_items, candidates).size:
        raise ValueError("Cold candidates are duplicate or occur in the warm training interactions")
    if not has_content[candidates].all() or not targets.item_idx.isin(candidates).all():
        raise ValueError("Validation eligibility does not match the content matrix")
    if not np.isin(users, train.user_idx.unique()).all():
        raise ValueError("Cold validation contains users without a warm history")
    relevance = np.zeros((len(users), len(candidates)), dtype=bool)
    relevance[np.searchsorted(users, targets.user_idx), np.searchsorted(candidates, targets.item_idx)] = True
    if relevance.sum() != len(targets):
        raise ValueError("Validation includes duplicate positive pairs")

    history = sparse.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train.user_idx, train.item_idx)),
        shape=(int(train.user_idx.max()) + 1, len(content)),
    )
    if history.nnz != len(train):
        raise ValueError("Warm training includes duplicate pairs")
    eligible_history = history[users]
    inverse_popularity = np.zeros(len(content), dtype=np.float32)
    inverse_popularity[warm_items] = 1 / np.sqrt(np.log1p(frequencies))
    downweighted_history = eligible_history.multiply(inverse_popularity).tocsr()
    rows = []

    def measure(name, scores):
        values = evaluate_scores(scores, relevance)
        rows.append({"scorer": name, **values})
        print(f"{name}: R@20={values['Recall@20']:.6f}, N@20={values['NDCG@20']:.6f}", flush=True)

    fusion_content = None
    for name, view in views.items():
        if args.fusion_from and name not in ("raw", "whiten_0.25"):
            continue
        centroid = unit_rows(eligible_history @ view) @ view[candidates].T
        measure(f"centroid_{name}", centroid)
        if args.fusion_from and name == "whiten_0.25":
            fusion_content = centroid
        if args.warm_holdout or args.fusion_from:
            continue
        if name in ("raw", "centered"):
            adjusted = unit_rows(downweighted_history @ view) @ view[candidates].T
            measure(f"centroid_{name}_inverse_popularity", adjusted)
        if name in ("raw", "centered", "whiten_0.25"):
            neighbors = nearest_warm_game_weights(view, warm_available, candidates)
            neighbor_scores = (eligible_history[:, warm_available] @ neighbors).toarray()
            measure(f"neighbors_{name}", neighbor_scores)
            prior = np.asarray(
                neighbors.T @ np.log1p(np.asarray(history[:, warm_available].sum(axis=0)).ravel())
            )
            prior = row_standardize(prior.reshape(1, -1))
            scores_with_prior = (1 - PRIOR_BLEND) * row_standardize(centroid) + PRIOR_BLEND * prior
            measure(f"centroid_{name}_with_warm_prior", scores_with_prior)

    fusion_epoch = None
    if args.fusion_from:
        projected, fusion_epoch = score_graph_checkpoint(args.fusion_from, content, users, candidates)
        measure("graph_projected_only", projected)
        normalized_projected = row_standardize(projected)
        normalized_content = row_standardize(fusion_content)
        for weight in PROJECTED_WEIGHTS:
            fused = (1 - weight) * normalized_content + weight * normalized_projected
            measure(f"whitened_centroid_graph_weight_{weight:.2f}", fused)

    results = pd.DataFrame(rows)
    results.to_csv(output / "validation_metrics.csv", index=False)
    best = max(rows, key=lambda row: row["NDCG@20"])
    inputs = (TRAIN, CONTENT) if args.warm_holdout else (TRAIN, CONTENT, CANDIDATES, TARGETS)
    config = {
        "run_id": args.run_id,
        "objective": "Compare content scoring with zero target-item training interactions",
        "evaluation_split": "warm_item_holdout" if args.warm_holdout else "archived_cold_validation",
        "warm_interactions": len(train),
        "warm_items_with_content": len(warm_available),
        "users": len(users),
        "candidates": len(candidates),
        "targets": len(targets),
        "neighbors_per_candidate": K_NEIGHBORS,
        "similarity_kernel_scale": KERNEL_SCALE,
        "warm_prior_blend": PRIOR_BLEND,
        "covariance_ridge_mean_eigenvalue_fraction": 0.10,
        "data_sha256": {path.relative_to(ROOT).as_posix(): file_sha256(path) for path in inputs},
    }
    if args.warm_holdout:
        config.update(warm_holdout_seed=WARM_HOLDOUT_SEED, warm_holdout_size=WARM_HOLDOUT_SIZE)
        pd.DataFrame({"item_idx": candidates}).to_csv(output / "heldout_items.csv", index=False)
    if args.fusion_from:
        config.update(
            fusion_from=args.fusion_from,
            fusion_epoch=fusion_epoch,
            graph_weights=PROJECTED_WEIGHTS,
            branch_normalization="Per-user unlabeled candidate mean and standard deviation",
        )
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps({"best": best, "seconds": perf_counter() - start}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
