import argparse
import importlib.util
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import scipy.sparse as sparse


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/v3/runs"
PLAN = ROOT / "experiments/v3/configs/frozen_cold_replication.json"
CONTENT = ROOT / "data/processed/content_embeddings/game_embeddings.npy"
ORIGINAL = ROOT / "data/splits/cold_start_rebalanced"
ORIGINAL_GRAPH = ROOT / "data/graphs/cold_start/normalized_adjacency.npz"
FRESH = ROOT / "experiments/v3/data/fresh-cold-seed6043"


def load_source(filename, alias):
    spec = importlib.util.spec_from_file_location(alias, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


content_scoring = load_source("optimize_cold_content_v3.py", "content_scoring")
teacher = load_source("teacher_feedback_content.py", "teacher_content")


def summarize(scores, users, relevance, coverage_eligible, *, ranked_out=None):
    discounts = 1 / np.log2(np.arange(2, 22))
    ideal = discounts.cumsum()
    count = relevance.sum(axis=1)
    if scores.shape != relevance.shape or not np.isfinite(scores).all() or np.any(count == 0):
        raise ValueError("Invalid frozen evaluation score matrix or relevance")
    if ranked_out is not None and ranked_out.shape != (len(users), min(20, relevance.shape[1])):
        raise ValueError("The optional ranking buffer must hold up to twenty items per user")
    exposure = np.zeros(relevance.shape[1], dtype=np.int64)
    per_user = np.zeros((len(users), 4))
    for start in range(0, len(users), 512):
        batch = slice(start, start + 512)
        ranked = np.argsort(-scores[batch], axis=1, kind="stable")[:, :20]
        if ranked_out is not None:
            ranked_out[batch] = ranked
        exposure += np.bincount(ranked[coverage_eligible[batch]].ravel(), minlength=relevance.shape[1])
        hits = np.take_along_axis(relevance[batch], ranked, axis=1)
        for offset, k in enumerate((10, 20)):
            at_k = hits[:, :k]
            per_user[batch, 2 * offset] = at_k.sum(axis=1) / count[batch]
            per_user[batch, 2 * offset + 1] = (at_k * discounts[: at_k.shape[1]]).sum(axis=1) / ideal[
                np.minimum(count[batch], k) - 1
            ]
    per_user[~coverage_eligible] = 0
    metrics = dict(zip(("Recall@10", "NDCG@10", "Recall@20", "NDCG@20"), per_user.mean(axis=0)))
    metrics["coverage@20"] = int(np.count_nonzero(exposure))
    metrics["top_10_exposure_share"] = float(np.sort(exposure)[-10:].sum() / max(1, exposure.sum()))
    return metrics, per_user


def main():
    parser = argparse.ArgumentParser(description='Evaluate a preselected content transform and graph blend without fitting to evaluation labels.')
    parser.add_argument("split", choices=("historical", "fresh"))
    parser.add_argument("--run-id", help="Write the evaluation to a new run directory")
    parser.add_argument("--fresh-fit-run", default="fresh-cold-seed6043-train")
    parser.add_argument("--content-baselines", action="store_true", help="Also evaluate Content-kNN and TF-IDF")
    args = parser.parse_args()
    run_id = args.run_id or f"frozen-cold-{args.split}"
    for name in (run_id, args.fresh_fit_run):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", name):
            parser.error("Run IDs must be safe directory names")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if plan["whitening_exponent"] != 0.25 or plan["covariance_ridge_mean_eigenvalue_fraction"] != 0.1:
        raise ValueError("Frozen content settings do not match the implemented transform")
    if args.split == "historical":
        train_path = ORIGINAL / "warm_train.csv"
        candidate_path = ORIGINAL / "cold_test_candidates.csv"
        target_path = ORIGINAL / "cold_test_interactions_content.csv"
        graph_path = ORIGINAL_GRAPH
        checkpoint_path = ROOT / plan["historical_checkpoint"]
        if content_scoring.file_sha256(checkpoint_path) != plan["historical_checkpoint_sha256"]:
            raise ValueError("Historical checkpoint differs from the frozen checkpoint")
    else:
        train_path = FRESH / "warm_train.csv"
        candidate_path = FRESH / "cold_test_candidates.csv"
        target_path = FRESH / "cold_test_interactions_content.csv"
        graph_path = FRESH / "normalized_adjacency.npz"
        checkpoint_path = RUNS / args.fresh_fit_run / "final_model.pt"

    output = RUNS / run_id
    output.mkdir(parents=True, exist_ok=False)
    content = np.load(CONTENT).astype(np.float32, copy=False)
    train = pd.read_csv(train_path, usecols=["user_idx", "item_idx"])
    candidate_ids = np.sort(pd.read_csv(candidate_path, usecols=["item_idx"]).item_idx.to_numpy())
    targets = pd.read_csv(target_path, usecols=["user_idx", "item_idx"])
    users = np.sort(targets.user_idx.unique())
    train_items = np.sort(train.item_idx.unique())
    has_content = np.linalg.norm(content, axis=1) > 1e-12
    candidate_degrees = teacher.checked_candidate_degrees(
        np.bincount(train.item_idx, minlength=len(content)), candidate_ids, teacher.STRICT_COLD
    )
    if not has_content[candidate_ids].all() or not targets.item_idx.isin(candidate_ids).all():
        raise ValueError("Ineligible evaluation candidates or targets")
    if not np.isin(users, train.user_idx.unique()).all():
        raise ValueError("A frozen evaluation user lacks a warm history")

    history = sparse.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train.user_idx, train.item_idx)),
        shape=(int(train.user_idx.max()) + 1, len(content)),
    )
    if history.nnz != len(train):
        raise ValueError("Duplicate warm interactions")
    history = history[users]
    valid_profile = np.asarray(history[:, has_content].sum(axis=1)).ravel() > 0
    warm_with_content = train_items[has_content[train_items]]
    views = content_scoring.fit_content_views(content, warm_with_content)
    whitened = views["whiten_0.25"]
    raw_scores = content_scoring.unit_rows(history @ content) @ content[candidate_ids].T
    white_scores = content_scoring.unit_rows(history @ whitened) @ whitened[candidate_ids].T
    graph_scores, epoch = content_scoring.score_graph_checkpoint(
        None, content, users, candidate_ids,
        checkpoint_path=checkpoint_path, train_path=train_path, graph_path=graph_path,
    )
    if epoch != plan["checkpoint_epoch"]:
        raise ValueError(f"The checkpoint must be from epoch {plan['checkpoint_epoch']}")
    weight = plan["projected_weight"]
    hybrid_scores = (
        (1 - weight) * content_scoring.row_standardize(white_scores)
        + weight * content_scoring.row_standardize(graph_scores)
    )
    relevance = np.zeros((len(users), len(candidate_ids)), dtype=bool)
    relevance[np.searchsorted(users, targets.user_idx), np.searchsorted(candidate_ids, targets.item_idx)] = True
    if relevance.sum() != len(targets):
        raise ValueError("Duplicate evaluation targets")

    rows = []
    saved_user = {"user_idx": users, "valid_content_profile": valid_profile}

    def record(name, matrix, eligible):
        values, per_user = summarize(matrix, users, relevance, eligible)
        rows.append({"scorer": name, **values})
        saved_user[f"{name}_recall20"] = per_user[:, 2]
        saved_user[f"{name}_ndcg20"] = per_user[:, 3]
        print(f"{args.split} {name}: R@20 {values['Recall@20']:.6f}, N@20 {values['NDCG@20']:.6f}", flush=True)

    all_users = np.ones(len(users), dtype=bool)
    record("raw_content", raw_scores, valid_profile)
    record("whitened_content", white_scores, valid_profile)
    record("graph_projected", graph_scores, all_users)
    record("fixed_fusion", hybrid_scores, all_users)
    del raw_scores, white_scores, graph_scores, hybrid_scores

    baseline_settings = None
    if args.content_baselines:
        baseline_settings = teacher.load_plan()
        knn_scores, knn_valid = teacher.score_knn(
            history, content, warm_with_content, candidate_ids,
            baseline_settings["content_knn"], content_scoring.nearest_warm_game_weights,
        )
        record("content_knn", knn_scores, knn_valid)
        del knn_scores
        lexical_scores, lexical_valid = teacher.score_tfidf(
            history, warm_with_content, candidate_ids, baseline_settings["tfidf_profile"]
        )
        record("tfidf_profile", lexical_scores, lexical_valid)

    differences = np.column_stack((
        saved_user["fixed_fusion_recall20"] - saved_user["whitened_content_recall20"],
        saved_user["fixed_fusion_ndcg20"] - saved_user["whitened_content_ndcg20"],
    ))
    rng = np.random.default_rng(plan["bootstrap_seed"])
    resampled = np.array([
        differences[rng.integers(0, len(users), len(users))].mean(axis=0)
        for _ in range(plan["bootstrap_replicates"])
    ])
    labels = ("Recall@20", "NDCG@20")
    deltas = {
        name: {
            "delta": float(differences.mean(axis=0)[index]),
            "paired_user_ci95": np.percentile(resampled[:, index], [2.5, 97.5]).tolist(),
        }
        for index, name in enumerate(labels)
    }
    summary = {
        "protocol": teacher.STRICT_COLD,
        "split": args.split,
        "users": len(users),
        "candidates": len(candidate_ids),
        "targets": len(targets),
        "training_interactions": len(train),
        "users_without_content_profile": int((~valid_profile).sum()),
        "maximum_candidate_training_degree": int(candidate_degrees.max()),
        "degree_routed_scorer_on_this_protocol": "whitened_content",
        "fusion_minus_whitened_content": deltas,
        "frozen_plan": plan,
        "data_sha256": {
            path.relative_to(ROOT).as_posix(): content_scoring.file_sha256(path)
            for path in (PLAN, CONTENT, train_path, graph_path, candidate_path, target_path, checkpoint_path)
        },
    }
    if baseline_settings is not None:
        summary["content_baseline_settings"] = baseline_settings
        for path in (teacher.PLAN, teacher.TEXT_FEATURES):
            summary["data_sha256"][path.relative_to(ROOT).as_posix()] = content_scoring.file_sha256(path)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(saved_user).to_csv(output / "paired_user_metrics.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
