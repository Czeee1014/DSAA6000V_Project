
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp


# ============================================================
# 1. Configuration
# ============================================================

PROCESSED_DIR = Path("data/processed")

SPLIT_DIR = Path("data/splits")

OUTPUT_DIR = Path("data/graphs")

USER_MAPPING_FILE = (
    PROCESSED_DIR / "user_mapping.csv"
)

ITEM_MAPPING_FILE = (
    PROCESSED_DIR / "item_mapping.csv"
)

SPARSITY_LEVELS = [
    "S100",
    "S80",
    "S60",
    "S40",
    "S20",
    "S10"
]


# ============================================================
# 2. Load and Validate ID Mappings
# ============================================================

def load_mappings():

    print("Loading ID mappings...")

    users = pd.read_csv(USER_MAPPING_FILE)

    items = pd.read_csv(
        ITEM_MAPPING_FILE,
        dtype={"game_id": str}
    )

    n_users = len(users)

    n_items = len(items)

    expected_users = np.arange(n_users)

    expected_items = np.arange(n_items)

    if not np.array_equal(
        np.sort(users["user_idx"].to_numpy()),
        expected_users
    ):

        raise ValueError(
            "User indices are not continuous."
        )

    if not np.array_equal(
        np.sort(items["item_idx"].to_numpy()),
        expected_items
    ):

        raise ValueError(
            "Item indices are not continuous."
        )

    print(f"Users: {n_users:,}")

    print(f"Items: {n_items:,}")

    print(f"Total graph nodes: {n_users + n_items:,}")

    return n_users, n_items


# ============================================================
# 3. Load Training Interactions
# ============================================================

def load_training_data(path):

    print(f"\nLoading: {path}")

    df = pd.read_csv(path)

    required_columns = [
        "user_idx",
        "item_idx"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["user_idx"] = df["user_idx"].astype("int64")

    df["item_idx"] = df["item_idx"].astype("int64")

    if df.duplicated(
        ["user_idx", "item_idx"]
    ).any():

        raise ValueError(
            "Duplicate user-item pairs detected."
        )

    return df


# ============================================================
# 4. Construct Bipartite Adjacency Matrix
# ============================================================

def build_adjacency(
    df,
    n_users,
    n_items
):

    print("Constructing sparse bipartite adjacency...")

    user_indices = df["user_idx"].to_numpy()

    item_indices = df["item_idx"].to_numpy()

    if (
        user_indices.min() < 0 or
        user_indices.max() >= n_users
    ):

        raise ValueError("User index out of bounds.")

    if (
        item_indices.min() < 0 or
        item_indices.max() >= n_items
    ):

        raise ValueError("Item index out of bounds.")

    # User nodes:
    # 0 ... n_users - 1
    #
    # Item nodes:
    # n_users ... n_users + n_items - 1

    item_nodes = n_users + item_indices

    # User -> Item
    rows = np.concatenate([
        user_indices,
        item_nodes
    ])

    # Item -> User
    cols = np.concatenate([
        item_nodes,
        user_indices
    ])

    # Binary, undirected graph.
    values = np.ones(
        len(rows),
        dtype=np.float32
    )

    n_nodes = n_users + n_items

    adjacency = sp.coo_matrix(
        (
            values,
            (rows, cols)
        ),
        shape=(n_nodes, n_nodes),
        dtype=np.float32
    ).tocsr()

    adjacency.sum_duplicates()

    adjacency.data[:] = 1.0

    adjacency.eliminate_zeros()

    adjacency.sort_indices()

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    expected_edges = 2 * len(df)

    if adjacency.nnz != expected_edges:

        raise ValueError(
            f"Unexpected adjacency nnz: "
            f"{adjacency.nnz}, "
            f"expected {expected_edges}"
        )

    # Check symmetry.
    difference = adjacency - adjacency.T

    if difference.nnz != 0:

        raise ValueError(
            "Adjacency matrix is not symmetric."
        )

    # Check no user-user or item-item edges.
    user_user = adjacency[:n_users, :n_users]

    item_item = adjacency[n_users:, n_users:]

    if user_user.nnz != 0 or item_item.nnz != 0:

        raise ValueError(
            "Invalid intra-type edges detected."
        )

    print(f"Adjacency shape: {adjacency.shape}")

    print(f"Directed edges: {adjacency.nnz:,}")

    print(f"Undirected interactions: {len(df):,}")

    return adjacency


# ============================================================
# 5. Symmetric Degree Normalization
# ============================================================

def normalize_adjacency(adjacency):

    print("Normalizing adjacency matrix...")

    degrees = np.asarray(
        adjacency.sum(axis=1)
    ).reshape(-1)

    inv_sqrt_degrees = np.zeros_like(
        degrees,
        dtype=np.float32
    )

    nonzero = degrees > 0

    inv_sqrt_degrees[nonzero] = (
        1.0 / np.sqrt(degrees[nonzero])
    )

    degree_matrix = sp.diags(
        inv_sqrt_degrees,
        format="csr"
    )

    normalized = (
        degree_matrix
        @ adjacency
        @ degree_matrix
    ).tocsr()

    normalized.eliminate_zeros()

    normalized.sort_indices()

    return normalized, degrees


# ============================================================
# 6. Save Graph and Statistics
# ============================================================

def save_graph(
    name,
    df,
    adjacency,
    normalized,
    degrees,
    n_users,
    n_items
):

    output_path = OUTPUT_DIR / name

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    # Original binary adjacency.
    sp.save_npz(
        output_path / "adjacency.npz",
        adjacency
    )

    # Symmetrically normalized adjacency.
    sp.save_npz(
        output_path / "normalized_adjacency.npz",
        normalized
    )

    # Save degree information.
    np.save(
        output_path / "node_degrees.npy",
        degrees
    )

    user_degrees = degrees[:n_users]

    item_degrees = degrees[
        n_users:n_users + n_items
    ]

    active_users = int(
        np.count_nonzero(user_degrees)
    )

    active_items = int(
        np.count_nonzero(item_degrees)
    )

    total_nodes = n_users + n_items

    stats = {

        "graph_name": name,

        "num_users": int(n_users),

        "num_items": int(n_items),

        "total_nodes": int(total_nodes),

        "active_users": active_users,

        "isolated_users": int(
            n_users - active_users
        ),

        "active_items": active_items,

        "isolated_items": int(
            n_items - active_items
        ),

        "interactions": int(len(df)),

        "undirected_edges": int(len(df)),

        "directed_edges": int(adjacency.nnz),

        "adjacency_shape": list(adjacency.shape),

        "adjacency_nnz": int(adjacency.nnz),

        "normalized_adjacency_nnz": int(
            normalized.nnz
        ),

        "user_degree_mean": float(
            user_degrees.mean()
        ),

        "item_degree_mean": float(
            item_degrees.mean()
        ),

        "user_degree_max": int(
            user_degrees.max()
        ),

        "item_degree_max": int(
            item_degrees.max()
        ),

        "normalization": (
            "D^(-1/2) A D^(-1/2)"
        ),

        "edge_weight": "Binary"
    }

    with open(
        output_path / "graph_stats.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stats,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\nGraph statistics:")

    print(json.dumps(
        stats,
        indent=4,
        ensure_ascii=False
    ))

    print(f"\nGraph saved to: {output_path}")


# ============================================================
# 7. Build One Graph
# ============================================================

def build_one_graph(
    name,
    split_file,
    n_users,
    n_items
):

    print("\n" + "=" * 55)

    print(f"BUILDING GRAPH: {name}")

    print("=" * 55)

    df = load_training_data(split_file)

    adjacency = build_adjacency(
        df,
        n_users,
        n_items
    )

    normalized, degrees = normalize_adjacency(
        adjacency
    )

    save_graph(
        name,
        df,
        adjacency,
        normalized,
        degrees,
        n_users,
        n_items
    )

    return len(df)


# ============================================================
# 8. Main
# ============================================================

if __name__ == "__main__":

    n_users, n_items = load_mappings()

    graph_configs = []

    # Standard Recommendation.
    graph_configs.append((
        "standard",
        SPLIT_DIR / "standard" / "train.csv"
    ))

    # Interaction Sparsity.
    for level in SPARSITY_LEVELS:

        graph_configs.append((
            f"sparsity/{level}",
            SPLIT_DIR / "sparsity" / level / "train.csv"
        ))

    # Strict Item Cold-Start.
    graph_configs.append((
        "cold_start",
        SPLIT_DIR /
        "cold_start_rebalanced" /
        "warm_train.csv"
    ))

    results = {}

    for name, split_file in graph_configs:

        if not split_file.exists():

            raise FileNotFoundError(
                f"Missing split file: {split_file}"
            )

        count = build_one_graph(
            name,
            split_file,
            n_users,
            n_items
        )

        results[name] = count

    print("\n========================================")

    print("ALL LIGHTGCN GRAPHS GENERATED")

    print("========================================")

    for name, count in results.items():

        print(f"{name}: {count:,} interactions")
