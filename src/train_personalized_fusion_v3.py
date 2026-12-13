import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import re
from shutil import copyfile
from time import perf_counter
import zipfile

import numpy as np
import pandas as pd
import scipy
import torch
import torch.nn.functional as functional


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "experiments/v3/configs/schedule_pilot.json"
RUNS_DIR = ROOT / "experiments/v3/runs"
RUN_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}"


def load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = load_module("fusion_v23_reference", "train_personalized_fusion_v2_3_controlled.py")
evaluation = load_module("fusion_v3_evaluation", "evaluate_fusion_v3.py")


def input_hashes(paths):
    hashes = {}
    for path in paths:
        checksum = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(chunk)
        hashes[path.relative_to(ROOT).as_posix()] = checksum.hexdigest()
    return hashes


def load_inputs(device):
    paths = [
        ROOT / path
        for path in (
            reference.TRAIN_FILE,
            reference.VAL_FILE,
            reference.WARM_ITEMS_FILE,
            reference.COLD_VAL_ITEMS_FILE,
            reference.VAL_CANDIDATES_FILE,
            reference.GRAPH_FILE,
            reference.CONTENT_FILE,
            reference.FEATURES_FILE,
        )
    ]
    train_path, val_path, warm_path, cold_path, candidate_path, graph_path, content_path, features_path = paths
    train = reference.read_interactions(train_path, "warm training")
    validation = reference.read_interactions(val_path, "cold validation")
    warm = reference.read_ids(warm_path)
    cold = reference.read_ids(cold_path)
    candidates = reference.read_ids(candidate_path)

    if not np.array_equal(np.sort(train.item_idx.unique()), warm) or np.intersect1d(warm, cold).size:
        raise ValueError("Training items differ from the warm partition or overlap cold items")
    if not np.isin(candidates, cold).all() or not validation.item_idx.isin(candidates).all():
        raise ValueError("Validation candidates or labels are outside the declared cold pool")
    if not validation.user_idx.isin(train.user_idx.unique()).all():
        raise ValueError("Validation includes users without warm history")

    content = np.load(content_path).astype(np.float32, copy=False)
    features = pd.read_csv(features_path, usecols=["item_idx", "has_any_content"])
    if content.shape != (reference.N_ITEMS, reference.CONTENT_DIM) or not np.isfinite(content).all():
        raise ValueError("Content features have invalid shape or nonfinite values")
    if not np.array_equal(features.item_idx.to_numpy(), np.arange(reference.N_ITEMS)):
        raise ValueError("Content flags are not ordered by item index")
    has_content = features.has_any_content.to_numpy(dtype=bool)
    if not np.array_equal(has_content, np.linalg.norm(content, axis=1) > 1e-12):
        raise ValueError("Stored content flags disagree with the embedding matrix")
    if not has_content[candidates].all():
        raise ValueError("Validation candidates include games without a content representation")

    warm_mask = np.zeros(reference.N_ITEMS, dtype=np.float32)
    warm_mask[warm] = 1
    adjacency = reference.make_adjacency(graph_path, device)
    training_nodes = torch.ones(adjacency.shape[0], dtype=torch.bool, device=device)
    training_nodes[reference.N_USERS:] = torch.from_numpy(warm_mask == 1).to(device)
    if adjacency._nnz() != 2 * len(train) or not training_nodes[adjacency.indices()].all():
        raise ValueError("Training adjacency has an unexpected edge count or includes a held-out node")

    profiles, valid_profiles, content_history_count = reference.build_profiles(train, content, has_content)
    history = np.log1p(content_history_count.astype(np.float32))
    history /= max(float(history.max()), 1.0)
    model = reference.CalibratedPersonalizedFusionLightGCN(
        content, has_content, warm_mask, profiles, history, valid_profiles
    ).to(device)
    truth, eval_users = reference.make_truth(validation)
    return model, adjacency, train, warm, candidates, truth, eval_users, input_hashes(paths)


def pair_scores(model, users, items, user_embeddings, item_embeddings, gate):
    projected = (user_embeddings[users] * item_embeddings[items]).sum(dim=1)
    profiles = functional.normalize(model.user_profiles[users], dim=1)
    content = functional.normalize(model.content[items], dim=1)
    semantic = (profiles * content).sum(dim=1)
    projected = (projected - model.cf_center) / model.cf_scale
    semantic = (semantic - model.semantic_center) / model.semantic_scale
    return gate * projected + (1 - gate) * semantic


def optimizer_step(optimizer, model):
    return int(optimizer.state.get(model.user_embedding.weight, {}).get("step", 0))


def read_resume_checkpoint(source, config, input_sha256):
    path = source / "last_checkpoint.pt"
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Resume requires a saved V3 ZIP checkpoint: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    old_config = checkpoint["config"]
    for key, value in config.items():
        if key not in ("objective", "epochs") and old_config.get(key) != value:
            raise ValueError(f"Training setting differs from the source run: {key}")
    if old_config["data_sha256"] != input_sha256:
        raise ValueError("Input files differ from the source run")
    if not 0 < checkpoint["epoch"] < config["epochs"]:
        raise ValueError("Target epoch count must exceed the saved epoch")
    return checkpoint


def train_epoch(model, adjacency, optimizer, train, warm, positives, rng, config, device):
    model.train()
    start_step = optimizer_step(optimizer, model)
    samples = 0
    total_loss = 0.0
    last_gradient_norm = 0.0
    sampling_digest = sha256()
    for _ in range(config["updates_per_epoch"]):
        user_embeddings, item_embeddings = model.propagate(adjacency)
        pairs = reference.sample_pairs(train, warm, positives, rng, config["batch_size"])
        for array in pairs:
            sampling_digest.update(array.tobytes())
        users, pos_ids, neg_ids = (
            torch.as_tensor(ids, dtype=torch.long, device=device) for ids in pairs
        )

        gate = evaluation.gates_for_users(model, user_embeddings, users)
        positive = pair_scores(model, users, pos_ids, user_embeddings, item_embeddings, gate)
        negative = pair_scores(model, users, neg_ids, user_embeddings, item_embeddings, gate)
        reg = (
            user_embeddings[users].square().sum(dim=1).mean()
            + item_embeddings[pos_ids].square().sum(dim=1).mean()
            + item_embeddings[neg_ids].square().sum(dim=1).mean()
        )
        loss = -functional.logsigmoid(positive - negative).mean() + config["bpr_regularization"] * reg

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        last_gradient_norm = float(
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["gradient_clip"], error_if_nonfinite=True
            )
        )
        optimizer.step()

        samples += len(users)
        total_loss += float(loss.detach()) * len(users)

    steps = optimizer_step(optimizer, model)
    if steps - start_step != config["updates_per_epoch"]:
        raise RuntimeError("Observed Adam updates do not match the configured schedule")
    if samples != config["batch_size"] * config["updates_per_epoch"]:
        raise RuntimeError("Observed pair count does not match the configured schedule")
    return {
        "train_loss": total_loss / samples,
        "optimizer_updates": steps - start_step,
        "optimizer_total_steps": steps,
        "training_pairs": samples,
        "pair_stream_sha256": sampling_digest.hexdigest(),
        "last_gradient_norm_before_clipping": last_gradient_norm,
    }


def main():
    parser = argparse.ArgumentParser(description='Run the versioned V3 schedule pilot on the archived warm/cold validation split.')
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--epochs", type=int, help="Total epochs including any restored epochs")
    parser.add_argument("--resume-run", help="Completed V3 run to continue into a new run directory")
    parser.add_argument(
        "--run-id", default=datetime.now(timezone.utc).strftime("schedule-pilot-%Y%m%dT%H%M%SZ")
    )
    args = parser.parse_args()
    for run_id in (args.run_id, args.resume_run):
        if run_id is not None and not re.fullmatch(RUN_ID_PATTERN, run_id):
            parser.error("run ID must be a single safe directory name")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.epochs is not None:
        config["epochs"] = args.epochs
    if any(
        not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1
        for key in ("epochs", "updates_per_epoch", "batch_size", "calibration_pairs")
    ):
        raise ValueError("Epochs, updates, batch size and calibration pairs must be positive integers")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this GPU pilot")

    device = torch.device("cuda:0")
    torch.set_num_threads(4)
    reference.seed_everything(config["initialization_seed"])
    output = RUNS_DIR / args.run_id
    source = RUNS_DIR / args.resume_run if args.resume_run else None
    output.mkdir(parents=True, exist_ok=False)
    total_start = perf_counter()

    print(f"Run {args.run_id} on {torch.cuda.get_device_name(device)}", flush=True)
    model, adjacency, train, warm, candidates, truth, users, hashes = load_inputs(device)
    positives = reference.make_positive_map(train)
    resume = None
    if source is not None:
        resume = read_resume_checkpoint(source, config, hashes)
        calibration = resume["config"]["calibration"]
    else:
        calibration_rng = np.random.default_rng(config["calibration_seed"])
        calibration_pairs = reference.sample_pairs(
            train, warm, positives, calibration_rng, config["calibration_pairs"]
        )
        calibration = reference.estimate_calibration(model, adjacency, calibration_pairs, device)
        model.set_calibration(calibration)

    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    config.update(
        reference_script="src/train_personalized_fusion_v2_3_controlled.py",
        protocol="Warm-only training and full eligible-cold validation",
        calibration=calibration,
        data_sha256=hashes,
        git_reference="07adf0c",
        train_interactions=len(train),
        validation_candidates=len(candidates),
        validation_users=len(users),
        resumed_from_run=args.resume_run,
        resumed_from_epoch=resume["epoch"] if resume else None,
        environment={
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "cuda_build": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "cuda_free_bytes_after_setup": free_bytes,
            "cuda_total_bytes": total_bytes,
            "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        },
    )
    reference.atomic_json(config, output / "config.json")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
        min_lr=config["minimum_learning_rate"],
    )
    rng = np.random.default_rng(config["training_seed"])
    best_epoch = 0
    best_validation = {}
    best_ndcg = -float("inf")
    history = []
    ablation_rows = []
    first_epoch = 1
    if resume is not None:
        model.load_state_dict(resume["model_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        scheduler.load_state_dict(resume["scheduler_state_dict"])
        torch.set_rng_state(resume["torch_cpu_rng_state"])
        torch.cuda.set_rng_state_all(resume["torch_cuda_rng_states"])
        rng.bit_generator.state = resume["training_rng_state"]
        best_epoch = resume["best_epoch"]
        best_ndcg = resume["best_ndcg20"]
        best_validation = resume["best_validation"]
        last_epoch = resume["epoch"]
        history = pd.read_csv(source / "training_history.csv", float_precision="round_trip").to_dict("records")
        ablation_rows = pd.read_csv(source / "validation_ablations.csv", float_precision="round_trip").to_dict("records")
        if len(history) != last_epoch or history[-1]["epoch"] != last_epoch:
            raise ValueError("Source history does not match the restored checkpoint")
        restored_steps = optimizer_step(optimizer, model)
        if restored_steps != history[-1]["optimizer_total_steps"] or restored_steps != last_epoch * config["updates_per_epoch"]:
            raise ValueError("Source history does not match the restored Adam step")
        copyfile(source / "best_model.pt", output / "best_model.pt")
        first_epoch = last_epoch + 1
        print(f"Restored epoch {last_epoch} and {restored_steps} Adam steps", flush=True)
        del resume

    for epoch in range(first_epoch, config["epochs"] + 1):
        torch.cuda.reset_peak_memory_stats(device)
        epoch_start = perf_counter()
        lr_before = optimizer.param_groups[0]["lr"]
        train_metrics = train_epoch(
            model, adjacency, optimizer, train, warm, positives, rng, config, device
        )
        print(
            f"Epoch {epoch}/{config['epochs']} training done. "
            f"Adam steps {train_metrics['optimizer_total_steps']}. Validating.",
            flush=True,
        )
        validation = evaluation.evaluate(model, adjacency, candidates, truth, users)
        personal = validation["scorers"]["personalized"]
        ndcg = personal["NDCG@20"]
        scheduler.step(ndcg)
        row = {
            "epoch": epoch,
            **train_metrics,
            "learning_rate_used": lr_before,
            "learning_rate_next": optimizer.param_groups[0]["lr"],
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
            "epoch_time_seconds": perf_counter() - epoch_start,
            "gate_mean": validation["gate_mean"],
            "gate_std": validation["gate_std"],
            **personal,
        }
        history.append(row)
        ablation_rows.extend(
            {"epoch": epoch, "scorer": name, **scores}
            for name, scores in validation["scorers"].items()
        )

        improved = ndcg > best_ndcg + config["minimum_checkpoint_delta"]
        if improved:
            best_epoch, best_ndcg, best_validation = epoch, ndcg, validation
        checkpoint = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_ndcg20": best_ndcg,
            "best_validation": best_validation,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "torch_cpu_rng_state": torch.get_rng_state(),
            "torch_cuda_rng_states": torch.cuda.get_rng_state_all(),
            "training_rng_state": rng.bit_generator.state,
            "config": config,
        }
        if improved:
            reference.atomic_torch_save(checkpoint, output / "best_model.pt")
        reference.atomic_torch_save(checkpoint, output / "last_checkpoint.pt")
        reference.atomic_csv(pd.DataFrame(history), output / "training_history.csv")
        reference.atomic_csv(pd.DataFrame(ablation_rows), output / "validation_ablations.csv")
        print(
            f"Epoch {epoch}: loss {row['train_loss']:.6f}, "
            f"Recall@20 {personal['Recall@20']:.6f}, NDCG@20 {ndcg:.6f}, "
            f"allocated {row['cuda_peak_allocated_mib']:.0f} MiB "
            f"and reserved {row['cuda_peak_reserved_mib']:.0f} MiB.",
            flush=True,
        )

    summary = {
        "run_id": args.run_id,
        "epochs": config["epochs"],
        "best_epoch": best_epoch,
        "best_ndcg20": best_ndcg,
        "best_validation": best_validation,
        "last_epoch": history[-1],
        "total_seconds": perf_counter() - total_start,
    }
    reference.atomic_json(summary, output / "summary.json")
    print(f"Finished {output}", flush=True)


if __name__ == "__main__":
    main()
