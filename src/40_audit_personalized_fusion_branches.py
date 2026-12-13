
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------
BASE = Path("data/splits/cold_start_rebalanced")
RESULT = Path("experiments/results/personalized_fusion")
OUT = RESULT / "branch_audit"

TRAIN = BASE / "warm_train.csv"
CONTENT = Path("data/processed/content_embeddings/game_embeddings.npy")
FEATURES = Path("data/processed/content_embeddings/content_features.csv")
WARM_ITEMS = BASE / "warm_items.csv"
GRAPH = Path("data/graphs/cold_start/normalized_adjacency.npz")
CHECKPOINT = RESULT / "best_model.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_USERS = 68403
N_ITEMS = 10050
CONTENT_DIM = 384
EMBED_DIM = 64
LAYERS = 3

SEED = 42
SAMPLE_SIZE = 300000
BATCH_SIZE = 8192


def load_ids(path):
    df = pd.read_csv(path)
    col = "item_idx" if "item_idx" in df else "item_index"
    return np.sort(df[col].astype(int).unique())


def section(name):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)


# --------------------------------------------------
# Model: must match script 39
# --------------------------------------------------
class PersonalizedFusionLightGCN(nn.Module):
    def __init__(self, content, has_content, warm_mask, profiles):
        super().__init__()

        self.user_embedding = nn.Embedding(N_USERS, EMBED_DIM)
        self.item_embedding = nn.Embedding(N_ITEMS, EMBED_DIM)

        self.register_buffer(
            "content", torch.tensor(content, dtype=torch.float32)
        )
        self.register_buffer(
            "content_mask",
            torch.tensor(has_content, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer(
            "warm_mask",
            torch.tensor(warm_mask, dtype=torch.float32).view(-1, 1)
        )
        self.register_buffer(
            "user_profiles",
            torch.tensor(profiles, dtype=torch.float32)
        )
        self.register_buffer(
            "profile_valid",
            torch.tensor(
                np.linalg.norm(profiles, axis=1) > 1e-12,
                dtype=torch.bool
            )
        )

        self.content_projection = nn.Linear(
            CONTENT_DIM, EMBED_DIM, bias=False
        )
        self.profile_projection = nn.Linear(
            CONTENT_DIM, EMBED_DIM, bias=False
        )
        self.gate_network = nn.Sequential(
            nn.Linear(EMBED_DIM * 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def propagate(self, adjacency):
        projected = (
            self.content_projection(self.content)
            * self.content_mask
        )
        initial_items = (
            self.item_embedding.weight * self.warm_mask
            + projected
        )

        x = torch.cat([
            self.user_embedding.weight,
            initial_items
        ], dim=0)

        layers = [x]

        for _ in range(LAYERS):
            x = torch.sparse.mm(adjacency, x)
            layers.append(x)

        final = torch.stack(layers, dim=1).mean(dim=1)

        return final[:N_USERS], final[N_USERS:]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    section("LOADING DATA")

    train = pd.read_csv(TRAIN)
    content = np.load(CONTENT).astype(np.float32)
    features = pd.read_csv(FEATURES)
    profiles = np.load(Path("experiments/results/cold_start_content_based/user_profiles_warm_only.npy")).astype(np.float32)

    warm_items = load_ids(WARM_ITEMS)
    warm_mask = np.zeros(N_ITEMS, dtype=np.float32)
    warm_mask[warm_items] = 1.0

    has_content = features.has_any_content.astype(bool).to_numpy()

    print("Training interactions:", len(train))
    print("Users:", train.user_idx.nunique())
    print("Warm items:", len(warm_items))

    section("LOADING CHECKPOINT")

    checkpoint = torch.load(
        CHECKPOINT, map_location=DEVICE, weights_only=False
    )

    model = PersonalizedFusionLightGCN(
        content,
        has_content.astype(np.float32),
        warm_mask,
        profiles
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    graph = sp.load_npz(GRAPH).tocoo().astype(np.float32)

    indices = np.vstack([
        graph.row, graph.col
    ]).astype(np.int64)

    adjacency = torch.sparse_coo_tensor(
        torch.from_numpy(indices),
        torch.from_numpy(graph.data),
        graph.shape,
        device=DEVICE
    ).coalesce()

    section("COMPUTING EMBEDDINGS")

    with torch.no_grad():
        user_emb, item_emb = model.propagate(adjacency)

        projected_content = (
            model.content_projection(model.content)
            * model.content_mask
        )

        profile_projected = model.profile_projection(
            model.user_profiles
        )

        gate_input = torch.cat([
            user_emb, profile_projected
        ], dim=1)

        gates = torch.sigmoid(
            model.gate_network(gate_input)
        ).squeeze(-1)

    # --------------------------------------------------
    # Sample warm BPR pairs
    # --------------------------------------------------
    section("SAMPLING WARM BPR PAIRS")

    rng = np.random.default_rng(SEED)

    users = train.user_idx.to_numpy(dtype=np.int64)
    items = train.item_idx.to_numpy(dtype=np.int64)

    positive_map = {
        int(u): set(g.item_idx.astype(int))
        for u, g in train.groupby("user_idx")
    }

    selected = rng.integers(
        0, len(train), size=SAMPLE_SIZE
    )

    sampled_users = users[selected]
    positive_items = items[selected]

    negative_items = np.empty(SAMPLE_SIZE, dtype=np.int64)

    for j, user in enumerate(sampled_users):
        positive_set = positive_map[int(user)]

        for _ in range(100):
            candidate = int(rng.choice(warm_items))
            if candidate not in positive_set:
                negative_items[j] = candidate
                break
        else:
            allowed = np.setdiff1d(
                warm_items,
                np.fromiter(positive_set, dtype=np.int64)
            )
            negative_items[j] = rng.choice(allowed)

    # --------------------------------------------------
    # Score branch diagnostics
    # --------------------------------------------------
    section("COMPUTING BRANCH SCORES")

    cf_pos_all = []
    cf_neg_all = []
    sem_pos_all = []
    sem_neg_all = []
    fused_pos_all = []
    fused_neg_all = []

    with torch.no_grad():
        for start in range(0, SAMPLE_SIZE, BATCH_SIZE):
            end = min(start + BATCH_SIZE, SAMPLE_SIZE)

            u = torch.tensor(
                sampled_users[start:end],
                dtype=torch.long, device=DEVICE
            )
            p = torch.tensor(
                positive_items[start:end],
                dtype=torch.long, device=DEVICE
            )
            n = torch.tensor(
                negative_items[start:end],
                dtype=torch.long, device=DEVICE
            )

            cf_pos = (user_emb[u] * item_emb[p]).sum(dim=1)
            cf_neg = (user_emb[u] * item_emb[n]).sum(dim=1)

            profile = F.normalize(
                model.user_profiles[u], dim=1, eps=1e-12
            )
            pos_content = F.normalize(
                model.content[p], dim=1, eps=1e-12
            )
            neg_content = F.normalize(
                model.content[n], dim=1, eps=1e-12
            )

            sem_pos = (profile * pos_content).sum(dim=1)
            sem_neg = (profile * neg_content).sum(dim=1)

            gate = gates[u]

            fused_pos = gate * cf_pos + (1-gate) * sem_pos
            fused_neg = gate * cf_neg + (1-gate) * sem_neg

            for target, value in [
                (cf_pos_all, cf_pos),
                (cf_neg_all, cf_neg),
                (sem_pos_all, sem_pos),
                (sem_neg_all, sem_neg),
                (fused_pos_all, fused_pos),
                (fused_neg_all, fused_neg)
            ]:
                target.append(value.cpu().numpy())

    arrays = {
        "cf_positive": np.concatenate(cf_pos_all),
        "cf_negative": np.concatenate(cf_neg_all),
        "semantic_positive": np.concatenate(sem_pos_all),
        "semantic_negative": np.concatenate(sem_neg_all),
        "fused_positive": np.concatenate(fused_pos_all),
        "fused_negative": np.concatenate(fused_neg_all)
    }

    report = {}

    for name, values in arrays.items():
        report[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "p10": float(np.quantile(values, .10)),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, .90))
        }

    report["branch_margins"] = {
        "cf": float(np.mean(
            arrays["cf_positive"] - arrays["cf_negative"]
        )),
        "semantic": float(np.mean(
            arrays["semantic_positive"] - arrays["semantic_negative"]
        )),
        "fused": float(np.mean(
            arrays["fused_positive"] - arrays["fused_negative"]
        ))
    }

    report["pairwise_win_rates"] = {
        name: float(np.mean(
            arrays[name + "_positive"] >
            arrays[name + "_negative"]
        ))
        for name in ["cf", "semantic", "fused"]
    }

    # --------------------------------------------------
    # Gate relationship with user history
    # --------------------------------------------------
    history = train.groupby("user_idx").size()
    history_counts = np.zeros(N_USERS, dtype=np.int64)
    history_counts[history.index.to_numpy(dtype=int)] = history.to_numpy()

    gate_np = gates.cpu().numpy()

    gate_df = pd.DataFrame({
        "user_idx": np.arange(N_USERS),
        "warm_history": history_counts,
        "gate": gate_np,
        "profile_norm": np.linalg.norm(profiles, axis=1)
    })

    gate_df["history_group"] = pd.cut(
        gate_df.warm_history,
        bins=[-1, 5, 10, 20, 50, 100, np.inf],
        labels=["0-5", "6-10", "11-20", "21-50", "51-100", "100+"]
    )

    grouped = gate_df.groupby(
        "history_group", observed=False
    ).agg(
        users=("user_idx", "count"),
        gate_mean=("gate", "mean"),
        gate_std=("gate", "std"),
        gate_p10=("gate", lambda x: x.quantile(.1)),
        gate_p90=("gate", lambda x: x.quantile(.9)),
        history_mean=("warm_history", "mean")
    ).reset_index()

    report["gate_summary"] = {
        "mean": float(gate_np.mean()),
        "std": float(gate_np.std()),
        "p10": float(np.quantile(gate_np, .1)),
        "p90": float(np.quantile(gate_np, .9)),
        "history_correlation": float(
            np.corrcoef(gate_np, history_counts)[0, 1]
        ),
        "profile_norm_correlation": float(
            np.corrcoef(
                gate_np,
                np.linalg.norm(profiles, axis=1)
            )[0, 1]
        )
    }

    report["checkpoint_epoch"] = int(checkpoint["epoch"])
    report["sampled_pairs"] = SAMPLE_SIZE
    report["branch_definition"] = (
        "Warm BPR CF and semantic branches evaluated on the same sampled "
        "warm positive-negative pairs."
    )

    with open(OUT / "branch_score_audit.json", "w") as f:
        json.dump(report, f, indent=4)

    grouped.to_csv(OUT / "gate_by_user_history.csv", index=False)

    print("\n========== BRANCH SCORE SUMMARY ==========")
    print(json.dumps(report, indent=4))
    print("\n========== GATE BY USER HISTORY ==========")
    print(grouped.to_string(index=False))
    print("\nSaved:", OUT / "branch_score_audit.json")
    print("Saved:", OUT / "gate_by_user_history.csv")


if __name__ == "__main__":
    main()
