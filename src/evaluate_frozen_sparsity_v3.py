import argparse
import importlib.util
import json
from pathlib import Path
import re
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/v3/runs"
SPLITS = ROOT / "data/splits/sparsity"
GRAPHS = ROOT / "data/graphs/sparsity"
ARCHIVE = ROOT / "experiments/final_phase4"
STANDARD = ROOT / "experiments/results"
PLAN = ROOT / "experiments/v3/configs/frozen_cold_replication.json"
CONTENT = ROOT / "data/processed/content_embeddings/game_embeddings.npy"
FRACTIONS = ("S100", "S40", "S20", "S10")
SCORERS = ("bpr_mf", "lightgcn", "raw_content", "whitened_content", "fixed_fusion")
GROUPS = ("0", "1–5", "6–20", "21+")


def load_source(filename, alias):
    spec = importlib.util.spec_from_file_location(alias, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


content_scoring = load_source("optimize_cold_content_v3.py", "sparse_content")
legacy = load_source("test_lightgcn_sparsity.py", "archived_sparse_lightgcn")
teacher = load_source("teacher_feedback_content.py", "teacher_sparse")


def archive_paths(level):
    if level == "S100":
        return (
            STANDARD / "bpr_mf/best_model.pt",
            STANDARD / "lightgcn_accumulation/LG_A4_extended/best_model.pt",
        )
    return (
        ARCHIVE / "bpr_mf_sparsity" / level / "best_model.pt",
        ARCHIVE / "lightgcn_sparsity_v2" / level / "best_model.pt",
    )


def load_model_state(path, level):
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Expected an archived ZIP checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    settings = checkpoint["config"]
    if level != "S100" and settings.get("split") != level:
        raise ValueError(f"Checkpoint does not identify split {level}: {path}")
    state = checkpoint["model_state_dict"]
    return state, int(checkpoint["best_epoch"]), settings


def require_full_reference(train, test, n_items):
    paths = (
        ("train.csv", train),
        ("test.csv", test),
    )
    for filename, frame in paths:
        standard = pd.read_csv(ROOT / "data/splits/standard" / filename, usecols=["user_idx", "item_idx"])
        observed = frame.user_idx.to_numpy(dtype=np.int64) * n_items + frame.item_idx.to_numpy()
        expected = standard.user_idx.to_numpy(dtype=np.int64) * n_items + standard.item_idx.to_numpy()
        if not np.array_equal(np.sort(observed), np.sort(expected)):
            raise ValueError(f"S100 does not match the standard checkpoint's {filename}")


def normalize_eligible(scores, eligible):
    clean = scores.masked_fill(~eligible, 0)
    count = eligible.sum(dim=1, keepdim=True).clamp_min(1)
    mean = clean.sum(dim=1, keepdim=True) / count
    deviations = (scores - mean).masked_fill(~eligible, 0)
    std = (deviations.square().sum(dim=1, keepdim=True) / count).sqrt().clamp_min(1e-6)
    return deviations / std


def rank_twenty(scores, eligible):
    masked = scores.masked_fill(~eligible, -torch.inf)
    top_scores, indices = torch.topk(masked, k=21, dim=1, sorted=True)
    ids, order = torch.sort(indices[:, :20], dim=1)
    ordered_scores = top_scores[:, :20].gather(1, order)
    by_score = torch.argsort(ordered_scores, dim=1, descending=True, stable=True)
    ids = ids.gather(1, by_score)
    edge_ties = (top_scores[:, 19] == top_scores[:, 20]) & torch.isfinite(top_scores[:, 19])
    if bool(edge_ties.any()):
        ids[edge_ties] = torch.argsort(
            masked[edge_ties], dim=1, descending=True, stable=True
        )[:, :20]
    scored = eligible.gather(1, ids)
    return ids.cpu().numpy(), scored.cpu().numpy()


def evaluate_level(level, test, content, device, graph_weight, routing=None):
    started = perf_counter()
    train_path = SPLITS / level / "train.csv"
    graph_path = GRAPHS / level / "normalized_adjacency.npz"
    bpr_path, light_path = archive_paths(level)
    train = pd.read_csv(train_path, usecols=["user_idx", "item_idx"])
    n_items = len(content)
    n_users = legacy.N_USERS
    if level == "S100":
        require_full_reference(train, test, n_items)
    bpr, bpr_epoch, bpr_config = load_model_state(bpr_path, level)
    graph, graph_epoch, graph_config = load_model_state(light_path, level)
    for cfg in (bpr_config, graph_config):
        if cfg.get("train_interactions", len(train)) != len(train):
            raise ValueError(f"Archived checkpoint used a different train row count for {level}")

    model = legacy.LightGCN(n_users, n_items, graph["user_embedding.weight"].shape[1], graph_config["n_layers"]).to(device)
    model.load_state_dict(graph)
    adjacency = legacy.load_graph(level, device)
    if adjacency._nnz() != len(train) * 2:
        raise ValueError(f"Archived graph edge count differs from the train file for {level}")
    with torch.inference_mode():
        graph_user, graph_item = model.compute_embeddings(adjacency)
    del adjacency, model
    bpr_user = bpr["user_embedding.weight"].to(device)
    bpr_item = bpr["item_embedding.weight"].to(device)

    all_ones = np.ones(len(train), dtype=np.float32)
    history = sparse.csr_matrix((all_ones, (train.user_idx, train.item_idx)), shape=(n_users, n_items))
    targets = sparse.csr_matrix(
        (np.ones(len(test), dtype=bool), (test.user_idx, test.item_idx)), shape=history.shape
    )
    if history.nnz != len(train) or targets.nnz != len(test) or history.multiply(targets).nnz:
        raise ValueError(f"Repeated or overlapping train/test pairs for {level}")

    degree = np.bincount(train.item_idx, minlength=n_items)
    teacher.checked_candidate_degrees(degree, np.arange(n_items), teacher.SPARSITY)
    bins = np.digitize(degree, (1, 6, 21))
    scorers = SCORERS
    if routing is not None:
        scorers += ("degree_routed_fusion",)
        item_weights = teacher.graph_weights(
            torch.as_tensor(degree, device=device), routing["full_collaborative_degree"]
        )
        has_graph = item_weights > 0
        all_items_have_graph = bool((degree > 0).all())
    has_content = np.linalg.norm(content, axis=1) > 1e-12
    warm_available = np.flatnonzero((degree > 0) & has_content)
    whitened = content_scoring.fit_content_views(content, warm_available)["whiten_0.25"]
    raw_profile = content_scoring.unit_rows(history @ content)
    white_profile = content_scoring.unit_rows(history @ whitened)
    valid_profile = np.asarray(history[:, has_content].sum(axis=1)).ravel() > 0
    raw_profile = torch.from_numpy(raw_profile).to(device)
    white_profile = torch.from_numpy(white_profile).to(device)
    raw_items = torch.from_numpy(content).to(device)
    white_items = torch.from_numpy(whitened).to(device)
    content_items = torch.as_tensor(has_content, device=device)
    users = np.sort(test.user_idx.unique())
    n_groups = len(GROUPS)
    group_target_counts = np.bincount(
        test.user_idx.to_numpy() * n_groups + bins[test.item_idx],
        minlength=n_users * n_groups,
    ).reshape(n_users, n_groups)
    target_counts = group_target_counts.sum(axis=1)
    aggregate = {name: np.zeros((n_groups + 1, 2)) for name in scorers}
    exposure = {name: np.zeros(n_items, dtype=np.int64) for name in scorers}
    discounts = 1 / np.log2(np.arange(2, 22))
    ideal = discounts.cumsum()

    with torch.inference_mode():
        for lo in range(0, len(users), 256):
            ids = users[lo:lo + 256]
            user_tensor = torch.as_tensor(ids, device=device)
            warm_edges = history[ids].tocoo()
            unrated = torch.ones((len(ids), n_items), dtype=torch.bool, device=device)
            unrated[warm_edges.row, warm_edges.col] = False
            can_use_content = torch.as_tensor(valid_profile[ids], device=device).unsqueeze(1) & content_items
            content_eligible = unrated & can_use_content

            bpr_scores = bpr_user[user_tensor] @ bpr_item.T
            graph_scores = graph_user[user_tensor] @ graph_item.T
            raw_scores = raw_profile[user_tensor] @ raw_items.T
            white_scores = white_profile[user_tensor] @ white_items.T
            graph_norm = normalize_eligible(graph_scores, unrated)
            white_norm = normalize_eligible(white_scores, content_eligible)
            fused = torch.where(
                can_use_content,
                (1 - graph_weight) * white_norm + graph_weight * graph_norm,
                graph_norm,
            )
            scores = (bpr_scores, graph_scores, raw_scores, white_scores, fused)
            masks = (unrated, unrated, content_eligible, content_eligible, unrated)
            if routing is not None:
                routed_graph = graph_norm if all_items_have_graph else normalize_eligible(
                    graph_scores, unrated & has_graph
                )
                routed, eligible = teacher.routed_scores(
                    routed_graph, white_norm, unrated, can_use_content, item_weights
                )
                scores += (routed,)
                masks += (eligible,)

            for name, score, mask in zip(scorers, scores, masks):
                ranked, scored = rank_twenty(score, mask)
                user_indices = np.broadcast_to(ids[:, None], ranked.shape)
                hit = targets[user_indices.ravel(), ranked.ravel()].A.reshape(ranked.shape) & scored
                acc = aggregate[name]
                all_counts = target_counts[ids]
                acc[0] += (
                    (hit.sum(axis=1) / all_counts).sum(),
                    ((hit * discounts).sum(axis=1) / ideal[np.minimum(all_counts, 20) - 1]).sum(),
                )
                ranked_groups = bins[ranked]
                for group in range(n_groups):
                    counts = group_target_counts[ids, group]
                    valid = counts > 0
                    relevant = (hit & (ranked_groups == group))[valid]
                    denominators = counts[valid]
                    acc[group + 1] += (
                        (relevant.sum(axis=1) / denominators).sum(),
                        ((relevant * discounts).sum(axis=1) / ideal[np.minimum(denominators, 20) - 1]).sum(),
                    )
                exposure[name] += np.bincount(ranked[scored], minlength=n_items)

    rows = []
    group_users = (group_target_counts[users] > 0).sum(axis=0)
    group_targets = group_target_counts[users].sum(axis=0)
    print(f"{level}: {len(train)} training pairs, BPR epoch {bpr_epoch}, LightGCN epoch {graph_epoch}", flush=True)
    for name in scorers:
        scores = aggregate[name]
        recall, ndcg = scores[0] / len(users)
        print(f"  {name}  R@20 {recall:.6f}  N@20 {ndcg:.6f}", flush=True)
        for index, label in enumerate(("all", *GROUPS)):
            user_count = len(users) if index == 0 else int(group_users[index - 1])
            target_count = len(test) if index == 0 else int(group_targets[index - 1])
            if not user_count:
                continue
            in_group = np.ones(n_items, dtype=bool) if index == 0 else bins == index - 1
            rows.append({
                "level": level, "scorer": name, "training_item_degree": label,
                "users": user_count, "targets": target_count,
                "Recall@20": scores[index, 0] / user_count, "NDCG@20": scores[index, 1] / user_count,
                "coverage@20": int(np.count_nonzero(exposure[name][in_group])),
            })
    run = {
        "level": level,
        "training_pairs": len(train),
        "users_without_content_profile": int((~valid_profile[users]).sum()),
        "bpr_checkpoint_epoch": bpr_epoch,
        "lightgcn_checkpoint_epoch": graph_epoch,
        "elapsed_seconds": perf_counter() - started,
        "data_sha256": {
            path.relative_to(ROOT).as_posix(): content_scoring.file_sha256(path)
            for path in (train_path, graph_path, bpr_path, light_path)
        },
    }
    return rows, run


def plot_curve(output):
    from matplotlib import pyplot as plt

    plot_path = output / "sparsity_curve.png"
    if plot_path.exists():
        raise FileExistsError(f"Sparsity figure already exists: {plot_path}")
    data = pd.read_csv(output / "metrics.csv")
    selected = data.loc[data.training_item_degree == "all"].copy()
    selected["retained_percent"] = selected.level.str.removeprefix("S").astype(int)
    order = (
        ("bpr_mf", "BPR-MF", "#252C37", "o", "-"),
        ("lightgcn", "LightGCN", "#3D659E", "s", "-"),
        ("degree_routed_fusion", "Degree-routed fusion", "#813F9D", "P", "-."),
        ("fixed_fusion", "Fixed 50/50 fusion", "#CB672F", "D", "--"),
        ("whitened_content", "Whitened content", "#178476", "^", "-"),
        ("raw_content", "Raw content", "#747E8B", "v", ":"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), layout="constrained")
    fig.suptitle("Steam recommendation as training interactions become sparse", fontweight="bold")
    for ax, metric in zip(axes, ("Recall@20", "NDCG@20")):
        for name, label, color, marker, style in order:
            group = selected.loc[selected.scorer == name].sort_values("retained_percent")
            if group.empty:
                continue
            ax.plot(group.retained_percent, group[metric], label=label, color=color,
                    marker=marker, linestyle=style, linewidth=1.9, markersize=5)
        ax.set(xlabel="Retained training interactions (%)", ylabel=metric,
               xticks=[10, 20, 40, 100], ylim=(0, None))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(plot_path, dpi=230, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Replay four archived sparsity levels with common ranking and content baselines.')
    parser.add_argument("--run-id", default="frozen-sparsity-curve")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--degree-routing", action="store_true", help="Also evaluate degree-routed fusion")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Run ID must be a safe directory name")
    output = RUNS / args.run_id
    if args.plot_only:
        plot_curve(output)
        return
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    routing = teacher.load_plan()["degree_routing"] if args.degree_routing else None
    if plan["whitening_exponent"] != 0.25 or plan["covariance_ridge_mean_eigenvalue_fraction"] != 0.1:
        raise ValueError("Frozen content configuration has changed")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for batched full-catalog sparse evaluation")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    content = np.load(CONTENT).astype(np.float32, copy=False)
    test_path = SPLITS / "test.csv"
    test = pd.read_csv(test_path, usecols=["user_idx", "item_idx"])
    if len(content) != legacy.N_ITEMS:
        raise ValueError("Content catalog size differs from the archived models")

    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "protocol": teacher.SPARSITY,
        "fixed_graph_weight": plan["projected_weight"],
        "candidate_policy": "Full 10,050-game catalog with the corresponding retained train positives masked",
        "content_eligibility_policy": "Content scorers abstain for missing profiles or metadata. Fusion uses graph alone there.",
        "degree_groups": "Groups use the current retained training graph. Ranking remains full-catalog.",
        "device": torch.cuda.get_device_name(device),
        "torch_version": str(torch.__version__),
        "data_sha256": {path.relative_to(ROOT).as_posix(): content_scoring.file_sha256(path) for path in (PLAN, CONTENT, test_path)},
        "levels": [],
    }
    if routing is not None:
        summary["degree_routing"] = routing
        summary["data_sha256"][teacher.PLAN.relative_to(ROOT).as_posix()] = content_scoring.file_sha256(teacher.PLAN)
    metrics = []
    for level in FRACTIONS:
        rows, settings = evaluate_level(level, test, content, device, plan["projected_weight"], routing)
        metrics.extend(rows)
        summary["levels"].append(settings)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_curve(output)


if __name__ == "__main__":
    main()
