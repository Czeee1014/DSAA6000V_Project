import argparse
import json
from pathlib import Path
import re
import runpy
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sparse
import torch


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/v3/configs/frozen_cold_replication.json"
CONTENT = ROOT / "data/processed/content_embeddings/game_embeddings.npy"
ORIGINAL_TRAIN = ROOT / "data/splits/cold_start_rebalanced/warm_train.csv"
DATA_DIR = ROOT / "experiments/v3/data/fresh-cold-seed6043"
RUNS = ROOT / "experiments/v3/runs"


def build_fresh_split(plan, content, has_content, pilot):
    if DATA_DIR.exists():
        summary_path = DATA_DIR / "split_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["item_seed"] != plan["fresh_item_seed"] or summary["cold_candidates"] != plan["fresh_item_count"]:
            raise ValueError("The saved fresh split does not match the frozen plan")
        saved = summary["data_sha256"]
        paths = tuple(ROOT / name for name in saved)
        if pilot["input_hashes"](paths) != saved:
            raise ValueError("A saved fresh split artifact has changed")
        return DATA_DIR / "warm_train.csv", DATA_DIR / "normalized_adjacency.npz"
    DATA_DIR.mkdir(parents=True, exist_ok=False)
    source = pilot["reference"].read_interactions(ORIGINAL_TRAIN, "archived warm interactions")
    exclude = ROOT / plan["excluded_previous_holdout"]
    if pilot["input_hashes"]((exclude,))[plan["excluded_previous_holdout"]] != plan["excluded_previous_holdout_sha256"]:
        raise ValueError("The previously inspected warm holdout has changed")
    previously_held = pd.read_csv(exclude, usecols=["item_idx"]).item_idx.to_numpy()
    eligible = np.setdiff1d(source.loc[has_content[source.item_idx], "item_idx"].unique(), previously_held)
    selection = np.random.default_rng(plan["fresh_item_seed"])
    candidates = np.sort(selection.choice(eligible, size=plan["fresh_item_count"], replace=False))
    target_mask = source.item_idx.isin(candidates)
    train = source.loc[~target_mask].copy()
    cold_rows = source.loc[target_mask]
    targets = cold_rows.loc[cold_rows.user_idx.isin(train.user_idx.unique())]
    if np.intersect1d(train.item_idx.unique(), candidates).size or targets.item_idx.nunique() != len(candidates):
        raise ValueError("The fresh split is not item-disjoint or a candidate has no eligible target")
    train_path = DATA_DIR / "warm_train.csv"
    graph_path = DATA_DIR / "normalized_adjacency.npz"
    candidates_path = DATA_DIR / "cold_test_candidates.csv"
    targets_path = DATA_DIR / "cold_test_interactions_content.csv"
    train.to_csv(train_path, index=False)
    pd.DataFrame({"item_idx": candidates}).to_csv(candidates_path, index=False)
    targets.to_csv(targets_path, index=False)

    n_users = pilot["reference"].N_USERS
    n_nodes = n_users + len(content)
    user_nodes = train.user_idx.to_numpy()
    item_nodes = n_users + train.item_idx.to_numpy()
    rows = np.concatenate((user_nodes, item_nodes))
    columns = np.concatenate((item_nodes, user_nodes))
    adjacency = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(n_nodes, n_nodes))
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    if adjacency.nnz != 2 * len(train) or np.any(degrees[n_users + candidates] != 0):
        raise ValueError("The new graph has duplicate edges or a cold item has nonzero degree")
    inverse_degree = np.zeros_like(degrees)
    active = degrees > 0
    inverse_degree[active] = 1 / np.sqrt(degrees[active])
    scale = sparse.diags(inverse_degree, dtype=np.float32)
    normalized = (scale @ adjacency @ scale).tocsr()
    normalized.sort_indices()
    sparse.save_npz(graph_path, normalized)

    split_summary = {
        "source": ORIGINAL_TRAIN.relative_to(ROOT).as_posix(),
        "source_train_edges": len(source),
        "train_edges": len(train),
        "train_items": train.item_idx.nunique(),
        "train_users": train.user_idx.nunique(),
        "cold_candidates": len(candidates),
        "cold_targets": len(targets),
        "cold_users": targets.user_idx.nunique(),
        "removed_targets_without_warm_user": len(cold_rows) - len(targets),
        "cold_graph_degree_sum": int(degrees[n_users + candidates].sum()),
        "both_directions_nnz": normalized.nnz,
        "prior_holdout_overlap": int(np.intersect1d(candidates, previously_held).size),
        "item_seed": plan["fresh_item_seed"],
        "data_sha256": pilot["input_hashes"]((train_path, graph_path, candidates_path, targets_path)),
    }
    pilot["reference"].atomic_json(split_summary, DATA_DIR / "split_summary.json")
    return train_path, graph_path


def main():
    parser = argparse.ArgumentParser(description='Rebuild a disjoint cold-item split and train the preselected V3 schedule.')
    parser.add_argument("--run-id", default="fresh-cold-seed6043-train")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Run ID must be a safe directory name")
    output = RUNS / args.run_id
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen fifteen-epoch fit")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    config = json.loads((ROOT / plan["fresh_training_config"]).read_text(encoding="utf-8"))
    config["epochs"] = plan["checkpoint_epoch"]
    rates = plan["fresh_learning_rates"]
    if len(rates) != config["epochs"] or rates[0] != config["learning_rate"]:
        raise ValueError("The frozen learning-rate schedule does not match the fit configuration")
    pilot = runpy.run_path(str(ROOT / "src/train_personalized_fusion_v3.py"))
    reference = pilot["reference"]
    torch.set_num_threads(4)

    content = np.load(CONTENT).astype(np.float32, copy=False)
    has_content = np.linalg.norm(content, axis=1) > 1e-12
    started = perf_counter()
    train_path, graph_path = build_fresh_split(plan, content, has_content, pilot)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    reference.seed_everything(config["initialization_seed"])

    train = reference.read_interactions(train_path, "fresh warm interactions")
    warm = np.sort(train.item_idx.unique())
    warm_mask = np.zeros(len(content), dtype=np.float32)
    warm_mask[warm] = 1
    profiles, valid, history_count = reference.build_profiles(train, content, has_content)
    history_feature = np.log1p(history_count.astype(np.float32))
    history_feature /= max(float(history_feature.max()), 1)
    model = reference.CalibratedPersonalizedFusionLightGCN(
        content, has_content, warm_mask, profiles, history_feature, valid,
    ).to(device)
    adjacency = reference.make_adjacency(graph_path, device)
    positives = reference.make_positive_map(train)
    calibration_rng = np.random.default_rng(config["calibration_seed"])
    calibration_pairs = reference.sample_pairs(train, warm, positives, calibration_rng, config["calibration_pairs"])
    calibration = reference.estimate_calibration(model, adjacency, calibration_pairs, device)
    model.set_calibration(calibration)
    config.update(
        objective="Replicate the fixed hybrid on newly held-out items",
        calibration=calibration,
        data_sha256=pilot["input_hashes"]((PLAN, train_path, graph_path, CONTENT)),
        learning_rates=rates,
        checkpoint_selection="Final epoch fixed before training",
        torch_version=str(torch.__version__),
        cuda_build=torch.version.cuda,
        device=torch.cuda.get_device_name(device),
        warm_edges=len(train),
    )
    reference.atomic_json(config, output / "config.json")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    rng = np.random.default_rng(config["training_seed"])
    history = []
    for epoch, lr in enumerate(rates, 1):
        optimizer.param_groups[0]["lr"] = lr
        started_epoch = perf_counter()
        row = pilot["train_epoch"](model, adjacency, optimizer, train, warm, positives, rng, config, device)
        history.append({
            "epoch": epoch,
            "learning_rate_used": lr,
            "epoch_time_seconds": perf_counter() - started_epoch,
            **row,
        })
        reference.atomic_csv(pd.DataFrame(history), output / "training_history.csv")
        print(f"Fresh epoch {epoch}/{len(rates)} Adam {row['optimizer_total_steps']} loss {row['train_loss']:.6f}", flush=True)

    checkpoint = {
        "epoch": len(rates),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "training_rng_state": rng.bit_generator.state,
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_states": torch.cuda.get_rng_state_all(),
        "config": config,
    }
    reference.atomic_torch_save(checkpoint, output / "final_model.pt")
    reference.atomic_json(
        {"epochs": len(rates), "last": history[-1], "total_seconds": perf_counter() - started},
        output / "summary.json",
    )
    print(f"Completed the frozen-epoch fresh-item fit in {output}", flush=True)


if __name__ == "__main__":
    main()
