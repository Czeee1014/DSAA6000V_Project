import numpy as np
import torch
import torch.nn.functional as functional


def gates_for_users(model, user_embeddings, user_ids):
    gate_input = torch.cat(
        (
            user_embeddings[user_ids],
            model.profile_projection(model.user_profiles[user_ids]),
            model.history_features[user_ids],
            model.profile_valid[user_ids],
        ),
        dim=1,
    )
    return torch.sigmoid(model.gate_network(gate_input)).squeeze(1)


@torch.inference_mode()
def evaluate(model, adjacency, candidates, truth, eval_users, batch_size=128):
    if not len(candidates) or np.any(candidates[1:] <= candidates[:-1]):
        raise ValueError("Candidates must be nonempty and ordered by unique item indices")

    model.eval()
    user_embeddings, item_embeddings = model.propagate(adjacency)
    device = user_embeddings.device
    users = torch.as_tensor(eval_users, dtype=torch.long, device=device)
    items = torch.as_tensor(candidates, dtype=torch.long, device=device)
    gates = gates_for_users(model, user_embeddings, users)
    global_mean = float(gates.mean())
    candidate_embedding = item_embeddings[items].T
    candidate_content = functional.normalize(model.content[items], dim=1).T

    relevance = np.zeros((len(eval_users), len(candidates)), dtype=bool)
    candidate_offsets = {int(item): index for index, item in enumerate(candidates)}
    for row, user_id in enumerate(eval_users):
        relevance[row, [candidate_offsets[item] for item in truth[int(user_id)]]] = True
    relevant_counts = relevance.sum(axis=1)
    if not len(relevant_counts) or np.any(relevant_counts == 0):
        raise ValueError("Each evaluation user must have at least one relevant candidate")

    modes = ("personalized", "global_mean", "fixed_half", "projected_only", "semantic_only")
    totals = {mode: np.zeros(4) for mode in modes}
    exposure = {mode: np.zeros(len(candidates), dtype=np.int64) for mode in modes}
    top_k = (10, 20)
    discounts = 1 / np.log2(np.arange(2, max(top_k) + 2))
    ideal_dcg = np.cumsum(discounts)

    for start in range(0, len(eval_users), batch_size):
        batch = slice(start, start + batch_size)
        user_ids = users[batch]
        profile = functional.normalize(model.user_profiles[user_ids], dim=1)
        projected = (user_embeddings[user_ids] @ candidate_embedding - model.cf_center) / model.cf_scale
        semantic = (profile @ candidate_content - model.semantic_center) / model.semantic_scale
        gate = gates[batch].unsqueeze(1)
        scores = {
            "personalized": gate * projected + (1 - gate) * semantic,
            "global_mean": global_mean * projected + (1 - global_mean) * semantic,
            "fixed_half": 0.5 * (projected + semantic),
            "projected_only": projected,
            "semantic_only": semantic,
        }

        n_relevant = relevant_counts[batch]
        for mode, score in scores.items():
            if not torch.isfinite(score).all():
                raise ValueError(f"Nonfinite validation scores for {mode}")
            ranked = np.argsort(-score.cpu().numpy(), kind="stable", axis=1)[:, :max(top_k)]
            exposure[mode] += np.bincount(ranked.ravel(), minlength=len(candidates))
            hits = np.take_along_axis(relevance[batch], ranked, axis=1)
            for offset, k in enumerate(top_k):
                at_k = hits[:, :k]
                recall = at_k.sum(axis=1) / n_relevant
                dcg = (at_k * discounts[: at_k.shape[1]]).sum(axis=1)
                ndcg = dcg / ideal_dcg[np.minimum(k, n_relevant) - 1]
                totals[mode][2 * offset : 2 * offset + 2] += (recall.sum(), ndcg.sum())

    rows = {}
    for mode in modes:
        average = (totals[mode] / len(eval_users)).tolist()
        rows[mode] = dict(zip(("Recall@10", "NDCG@10", "Recall@20", "NDCG@20"), average))
        rows[mode]["coverage@20"] = int(np.count_nonzero(exposure[mode]))
        rows[mode]["top_10_item_exposure_share"] = float(
            np.sort(exposure[mode])[-10:].sum() / exposure[mode].sum()
        )
    return {
        "users_evaluated": len(eval_users),
        "validation_interactions": int(relevant_counts.sum()),
        "cold_validation_candidates": len(candidates),
        "gate_mean": global_mean,
        "gate_std": float(gates.std(unbiased=False)),
        "scorers": rows,
    }
