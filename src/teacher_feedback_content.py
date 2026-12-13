import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "experiments/v3/configs/teacher_feedback.json"
TEXT_FEATURES = ROOT / "data/processed/content_embeddings/content_features.csv"
STRICT_COLD = "strict_item_cold_start"
SPARSITY = "interaction_sparsity"


def load_plan():
    return json.loads(PLAN.read_text(encoding="utf-8"))


def checked_candidate_degrees(training_degrees, candidates, protocol):
    if protocol not in (STRICT_COLD, SPARSITY):
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    if np.any(training_degrees < 0):
        raise ValueError("Training degrees must be nonnegative")
    if (
        len(candidates) == 0
        or len(np.unique(candidates)) != len(candidates)
        or candidates.min() < 0
        or candidates.max() >= len(training_degrees)
    ):
        raise ValueError("Candidates must be distinct, valid item indices")
    degrees = training_degrees[candidates]
    if protocol == STRICT_COLD and np.any(degrees != 0):
        raise ValueError("Strict item cold start requires zero training edges for every candidate")
    return degrees


def score_knn(history, content, warm_with_content, candidates, settings, weights_for_candidates):
    affinity = weights_for_candidates(
        content,
        warm_with_content,
        candidates,
        neighbors=settings["neighbors_per_candidate"],
        kernel_scale=settings["cosine_kernel_scale"],
    )
    scores = (history[:, warm_with_content] @ affinity).tocsr()
    return scores.toarray(), scores.getnnz(axis=1) > 0


def score_tfidf(history, warm_with_content, candidates, settings):
    import pandas as pd

    features = pd.read_csv(TEXT_FEATURES, usecols=["item_idx", "encoder_text"], keep_default_na=False)
    if not np.array_equal(features.item_idx.to_numpy(), np.arange(history.shape[1])):
        raise ValueError("Lexical metadata must be aligned to item indices")
    scores, valid, _ = score_tfidf_documents(
        history, warm_with_content, candidates, settings, features.encoder_text.to_numpy()
    )
    return scores, valid


def score_tfidf_documents(history, warm_with_content, candidates, settings, documents):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    if len(documents) != history.shape[1]:
        raise ValueError("Documents must cover the catalog in item-index order")
    vectorizer = TfidfVectorizer(
        ngram_range=tuple(settings["ngram_range"]),
        min_df=settings["min_document_frequency"],
        max_features=settings["maximum_features"],
        dtype=np.float32,
        sublinear_tf=True,
    )
    warm_terms = vectorizer.fit_transform(documents[warm_with_content])
    candidate_terms = vectorizer.transform(documents[candidates])
    warm_history = history[:, warm_with_content]
    scores = np.empty((history.shape[0], len(candidates)), dtype=np.float32)
    valid = np.zeros(history.shape[0], dtype=bool)
    for start in range(0, history.shape[0], 512):
        batch = slice(start, start + 512)
        profiles = normalize(warm_history[batch] @ warm_terms, copy=False)
        scores[batch] = (profiles @ candidate_terms.T).toarray()
        valid[batch] = profiles.getnnz(axis=1) > 0
    return scores, valid, candidate_terms.getnnz(axis=1) > 0


def graph_weights(training_degrees, full_collaborative_degree):
    if full_collaborative_degree < 1:
        raise ValueError("The graph weight cutoff must be positive")
    return (training_degrees / full_collaborative_degree).clamp(0, 1)


def routed_scores(graph, content, unrated, can_use_content, weights):
    import torch

    can_use_graph = unrated & (weights > 0)
    can_use_content = unrated & can_use_content
    combined = (1 - weights) * content + weights * graph
    scores = torch.where(
        can_use_graph & can_use_content,
        combined,
        torch.where(can_use_graph, graph, content),
    )
    return scores, can_use_graph | can_use_content
