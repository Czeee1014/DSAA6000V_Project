
import shutil
from pathlib import Path

import pandas as pd
import torch


directory = Path(
    "experiments/results/lightgcn_accumulation/LG_A4_extended"
)

last_path = directory / "last_checkpoint.pt"
best_path = directory / "best_model.pt"
history_path = directory / "training_history.csv"

# ------------------------------------------------------------
# 1. Verify files
# ------------------------------------------------------------

for path in [last_path, best_path, history_path]:

    if not path.exists():
        raise FileNotFoundError(path)

# ------------------------------------------------------------
# 2. Load latest checkpoint and complete history
# ------------------------------------------------------------

checkpoint = torch.load(
    last_path,
    map_location="cpu",
    weights_only=False
)

history = pd.read_csv(history_path)

latest_epoch = int(checkpoint["epoch"])

if int(history["epoch"].max()) != latest_epoch:

    raise ValueError(
        "History and checkpoint epochs do not match."
    )

# Find the actual maximum NDCG in the complete history.
best_idx = history["NDCG@20"].idxmax()

best_row = history.loc[best_idx]

actual_best_epoch = int(best_row["epoch"])

actual_best_ndcg = float(best_row["NDCG@20"])

print("Latest checkpoint epoch:", latest_epoch)

print("Actual best epoch:", actual_best_epoch)

print("Actual best NDCG@20:", actual_best_ndcg)

print("Previously recorded best epoch:", checkpoint["best_epoch"])

print("Previously recorded best NDCG@20:", checkpoint["best_ndcg20"])

# ------------------------------------------------------------
# 3. Safety check
# ------------------------------------------------------------

if actual_best_epoch != latest_epoch:

    raise RuntimeError(
        "The actual best epoch is not the latest checkpoint. "
        "Automatic synchronization is unsafe. "
        "No files were modified."
    )

if actual_best_ndcg <= float(checkpoint["best_ndcg20"]):

    print("Checkpoint is already up to date.")
    raise SystemExit(0)

# ------------------------------------------------------------
# 4. Backup original files
# ------------------------------------------------------------

best_backup = directory / "best_model_before_sync_278.pt"

last_backup = directory / "last_checkpoint_before_sync_278.pt"

shutil.copy2(best_path, best_backup)

shutil.copy2(last_path, last_backup)

# ------------------------------------------------------------
# 5. Update best metadata using latest checkpoint
# ------------------------------------------------------------

checkpoint["best_epoch"] = actual_best_epoch

checkpoint["best_ndcg20"] = actual_best_ndcg

checkpoint["best_validation"] = {

    "users_evaluated": int(best_row["users_evaluated"]),

    "Recall@10": float(best_row["Recall@10"]),

    "NDCG@10": float(best_row["NDCG@10"]),

    "Recall@20": float(best_row["Recall@20"]),

    "NDCG@20": actual_best_ndcg
}

# ------------------------------------------------------------
# 6. Save synchronized last and best checkpoints
# ------------------------------------------------------------

torch.save(
    checkpoint,
    last_path
)

torch.save(
    checkpoint,
    best_path
)

# ------------------------------------------------------------
# 7. Verify
# ------------------------------------------------------------

verified = torch.load(
    last_path,
    map_location="cpu",
    weights_only=False
)

print("\n========== CHECKPOINT SYNCHRONIZATION ==========")

print("Last Epoch:", verified["epoch"])

print("Best Epoch:", verified["best_epoch"])

print("Best NDCG@20:", verified["best_ndcg20"])

print("Adam State:", bool(verified["optimizer_state_dict"]))

print("Scheduler State:", bool(verified["scheduler_state_dict"]))

print("Original best backup:", best_backup)

print("Original last backup:", last_backup)

print("\nCHECKPOINT SYNCHRONIZATION PASSED.")
