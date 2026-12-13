import argparse
import json
from pathlib import Path
import re
import runpy
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/v3/runs"
DEFAULT_RUN = "cold-text-diagnostics"
FIELDS = {
    "genre": ("genres_text", "Genres: ", "."),
    "tags": ("tags_text", "Tags: ", "."),
    "description": ("description_text", "Description: ", ""),
}
ABLATIONS = {
    "tfidf_all_fields": None,
    "tfidf_no_title": ("genre", "tags", "description"),
    "tfidf_tags_genres": ("genre", "tags"),
    "tfidf_description": ("description",),
}
BOOTSTRAP_SEED = 417
BOOTSTRAP_REPLICATES = 1000
MIN_CASE_TARGETS = 100
PREFIX_TOKEN = re.compile(r"[^\W\d_][^\W_]+", re.UNICODE)


def build_documents(features, fields):
    if fields is None:
        return features.encoder_text.to_numpy()
    documents = pd.Series("", index=features.index, dtype="object")
    for field in fields:
        column, prefix, suffix = FIELDS[field]
        value = features[column]
        part = (prefix + value + suffix).where(value.ne(""), "")
        documents = documents + " " + part
    return documents.str.strip().to_numpy()


def prefix_key(name):
    words = [word for word in PREFIX_TOKEN.findall(name.casefold()) if word not in ENGLISH_STOP_WORDS]
    return tuple(words[:2]) if len(words) >= 2 else None


def matching_titles(names, warm_items, candidates):
    index = {}
    for item in warm_items:
        key = prefix_key(names[item])
        if key is not None:
            index.setdefault(key, names[item])
    return np.asarray([index.get(prefix_key(names[item]), "") for item in candidates])


def paired_interval(per_user, reference):
    delta = per_user[:, 3] - reference[:, 3]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.array([delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(BOOTSTRAP_REPLICATES)])
    return {"ndcg20_delta": float(delta.mean()), "paired_user_ci95": np.quantile(draws, [0.025, 0.975]).tolist()}


def common_support_metrics(relevance, ranked, valid, supported):
    counts = relevance[:, supported].sum(axis=1)
    included = counts > 0
    if not included.any():
        raise ValueError("Text ablations have no jointly supported targets")
    predictions = ranked[included]
    hits = np.take_along_axis(relevance[included], predictions, axis=1) & supported[predictions]
    hits[~valid[included]] = False
    discount = 1 / np.log2(np.arange(2, hits.shape[1] + 2))
    denom = counts[included]
    return {
        "common_support_users": int(included.sum()),
        "common_support_targets": int(denom.sum()),
        "common_support_recall20": float((hits.sum(axis=1) / denom).mean()),
        "common_support_ndcg20": float(((hits * discount).sum(axis=1) / discount.cumsum()[
            np.minimum(denom, hits.shape[1]) - 1
        ]).mean()),
    }


def summarize_prefixes(methods, counts, match):
    rows = []
    for label, mask in (("shared_warm_title_prefix", match != ""), ("other_titles", match == "")):
        targets = int(counts[mask].sum())
        if not targets:
            continue
        for name, values in methods.items():
            hits = int(values["item_hits"][mask].sum())
            rows.append({
                "title_group": label,
                "scorer": name,
                "candidates": int(mask.sum()),
                "targets": targets,
                "target_hits_at_20": hits,
                "target_hit_rate_at_20": hits / targets,
            })
    return pd.DataFrame(rows)


def select_cases(exposure):
    supported = exposure.loc[exposure.targets >= MIN_CASE_TARGETS].copy()
    supported["tfidf_minus_whitened_hit_rate"] = (
        supported.tfidf_all_fields_hits - supported.whitened_content_hits
    ) / supported.targets
    directions = []
    for label, sign in (("tfidf_advantage", 1), ("whitened_advantage", -1)):
        side = supported.loc[sign * supported.tfidf_minus_whitened_hit_rate > 0]
        side = side.sort_values(["tfidf_minus_whitened_hit_rate", "item_idx"], ascending=[sign < 0, True])
        directions.append(side.head(2).assign(selection=label))
    return pd.concat(directions, ignore_index=True)


def evaluate(split, root):
    cold = runpy.run_path(str(ROOT / "src/evaluate_frozen_cold_v3.py"))
    teacher = cold["teacher"]
    content_scoring = cold["content_scoring"]
    metadata = cold["ORIGINAL"] if split == "historical" else cold["FRESH"]
    train_path = metadata / "warm_train.csv"
    candidate_path = metadata / "cold_test_candidates.csv"
    target_path = metadata / "cold_test_interactions_content.csv"
    features_path = teacher.TEXT_FEATURES
    settings = teacher.load_plan()["tfidf_profile"]
    embedding_path = cold["CONTENT"]

    output = root / split
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    content = np.load(embedding_path).astype(np.float32, copy=False)
    features = pd.read_csv(features_path, usecols=[
        "item_idx", "game_name", "genres_text", "tags_text", "description_text", "encoder_text",
    ], keep_default_na=False)
    n_items = len(content)
    if not np.array_equal(features.item_idx.to_numpy(), np.arange(n_items)):
        raise ValueError("Text fields and content embeddings differ in item order")

    train = pd.read_csv(train_path, usecols=["user_idx", "item_idx"])
    candidates = np.sort(pd.read_csv(candidate_path, usecols=["item_idx"]).item_idx.to_numpy())
    targets = pd.read_csv(target_path, usecols=["user_idx", "item_idx"])
    users = np.sort(targets.user_idx.unique())
    degree = np.bincount(train.item_idx, minlength=n_items)
    teacher.checked_candidate_degrees(degree, candidates, teacher.STRICT_COLD)
    if not targets.item_idx.isin(candidates).all() or not np.isin(users, train.user_idx.unique()).all():
        raise ValueError("A cold target or user is outside the frozen cohort")

    has_content = np.linalg.norm(content, axis=1) > 1e-12
    warm_with_content = np.flatnonzero((degree > 0) & has_content)
    history = sparse.csr_matrix(
        (np.ones(len(train), dtype=np.float32), (train.user_idx, train.item_idx)),
        shape=(int(train.user_idx.max()) + 1, n_items),
    )
    if history.nnz != len(train):
        raise ValueError("Repeated training interactions")
    history = history[users]
    relevance = np.zeros((len(users), len(candidates)), dtype=bool)
    relevance[np.searchsorted(users, targets.user_idx), np.searchsorted(candidates, targets.item_idx)] = True
    if relevance.sum() != len(targets):
        raise ValueError("Repeated cold targets")
    target_count_by_item = relevance.sum(axis=0)
    methods = {}

    def add_method(name, scores, valid, candidate_support):
        rankings = np.empty((len(users), min(20, len(candidates))), dtype=np.int32)
        metrics, per_user = cold["summarize"](scores, users, relevance, valid, ranked_out=rankings)
        recommendations = rankings[valid]
        result_hits = np.take_along_axis(relevance[valid], recommendations, axis=1)
        methods[name] = {
            "metrics": {
                **metrics,
                "valid_profiles": int(valid.sum()),
                "candidates_with_vector": int(candidate_support.sum()),
            },
            "per_user": per_user,
            "valid": valid,
            "candidate_support": candidate_support,
            "rankings": rankings,
            "exposure": np.bincount(recommendations.ravel(), minlength=len(candidates)),
            "item_hits": np.bincount(recommendations[result_hits], minlength=len(candidates)),
        }
        print(
            f"{split} {name}: R@20 {metrics['Recall@20']:.6f}, "
            f"N@20 {metrics['NDCG@20']:.6f}, coverage {metrics['coverage@20']}",
            flush=True,
        )

    for name, fields in ABLATIONS.items():
        scores, valid, support = teacher.score_tfidf_documents(
            history, warm_with_content, candidates, settings, build_documents(features, fields)
        )
        add_method(name, scores, valid, support)
        del scores
    whitened = content_scoring.fit_content_views(content, warm_with_content)["whiten_0.25"]
    valid_profile = np.asarray(history[:, has_content].sum(axis=1)).ravel() > 0
    semantic_scores = content_scoring.unit_rows(history @ whitened) @ whitened[candidates].T
    add_method("whitened_content", semantic_scores, valid_profile, has_content[candidates])
    del semantic_scores

    expected = pd.read_csv(RUNS / f"teacher-cold-{split}" / "metrics.csv").set_index("scorer")
    for previous, current in (("tfidf_profile", "tfidf_all_fields"), ("whitened_content", "whitened_content")):
        for metric in ("Recall@20", "NDCG@20"):
            if abs(expected.loc[previous, metric] - methods[current]["metrics"][metric]) > 2e-6:
                raise ValueError(f"{current} no longer reproduces the frozen {split} result")

    supported = np.logical_and.reduce([methods[name]["candidate_support"] for name in ABLATIONS])
    rows = []
    names = features.game_name.to_numpy()
    warm_title_match = matching_titles(names, np.flatnonzero(degree), candidates)
    exposures = {
        "item_idx": candidates, "game_name": names[candidates],
        "matching_warm_title_example": warm_title_match, "targets": target_count_by_item,
    }
    for name, data in methods.items():
        metrics = common_support_metrics(relevance, data["rankings"], data["valid"], supported)
        rows.append({"scorer": name, **data["metrics"], **metrics})
        exposures[f"{name}_exposure"] = data["exposure"]
        exposures[f"{name}_hits"] = data["item_hits"]

    exposure_frame = pd.DataFrame(exposures)
    pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
    exposure_frame.to_csv(output / "item_exposure.csv", index=False)
    summarize_prefixes(methods, target_count_by_item, warm_title_match).to_csv(
        output / "title_prefix_diagnostics.csv", index=False
    )
    select_cases(exposure_frame).to_csv(output / "game_examples.csv", index=False)
    result = {
        "protocol": teacher.STRICT_COLD,
        "split": split,
        "users": len(users),
        "candidates": len(candidates),
        "targets": len(targets),
        "warm_items_with_content": len(warm_with_content),
        "tfidf_settings": settings,
        "ablation_fields": ABLATIONS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "min_game_examples_targets": MIN_CASE_TARGETS,
        "title_minus_no_title": paired_interval(
            methods["tfidf_all_fields"]["per_user"], methods["tfidf_no_title"]["per_user"]
        ),
        "tfidf_minus_whitened": paired_interval(
            methods["tfidf_all_fields"]["per_user"], methods["whitened_content"]["per_user"]
        ),
        "elapsed_seconds": perf_counter() - started,
        "data_sha256": {
            path.relative_to(ROOT).as_posix(): content_scoring.file_sha256(path)
            for path in (train_path, candidate_path, target_path, features_path, embedding_path, teacher.PLAN)
        },
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def plot_exposure(root):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    path = root / "cold_exposure_distribution.png"
    if path.exists():
        raise FileExistsError(f"Figure already exists: {path}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.15), layout="constrained")
    fig.suptitle("Cold-start recommendation exposure", fontweight="bold")
    for ax, split, label in zip(axes, ("historical", "fresh"), ("Historical cold test", "New item holdout")):
        data = pd.read_csv(root / split / "item_exposure.csv")
        for col, title, color, style in (
            ("tfidf_all_fields_exposure", "TF-IDF", "#795493", "-"),
            ("whitened_content_exposure", "Whitened MiniLM", "#087D75", "--"),
        ):
            exposure = np.sort(data[col].to_numpy())[::-1]
            ranked = np.arange(1, len(exposure) + 1)
            ax.semilogx(ranked, exposure.cumsum() / exposure.sum(), color=color, linestyle=style,
                        label=f"{title} ({np.count_nonzero(exposure)}/{len(exposure)} covered)", linewidth=2.3)
        ax.axvline(10, color="#9A9DA5", linewidth=1, linestyle=":")
        ax.set(title=label, xlabel="Games ordered by Top-20 exposure (log scale)",
               ylabel="Cumulative share of recommendation slots", ylim=(0, 1.03))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.savefig(path, dpi=225, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Analyze cold-start text fields and where lexical and semantic rankings differ.')
    parser.add_argument("partition", choices=("historical", "fresh", "plot"))
    parser.add_argument("--run-id", default=DEFAULT_RUN)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("Run ID must be a safe directory name")
    root = RUNS / args.run_id
    if args.partition == "plot":
        plot_exposure(root)
    else:
        evaluate(args.partition, root)


if __name__ == "__main__":
    main()
