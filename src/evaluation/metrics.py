import numpy as np


def recall_at_k(ranked, relevant, k):
    # Fraction of the user's held-out games that appear in the top-K
    top_k = ranked[:k]
    hits = 0
    for code in top_k:
        if code in relevant:
            hits += 1
    return hits / len(relevant)


def ndcg_at_k(ranked, relevant, k):
    # Normalised Discounted Cumulative Gain at K
    top_k = ranked[:k]

    dcg = 0.0
    for position, code in enumerate(top_k, start=1):
        if code in relevant:
            dcg += 1.0 / np.log2(position + 1)

    ideal_hits = min(len(relevant), k)      # relevant games at the top
    idcg = 0.0
    for position in range(1, ideal_hits + 1):
        idcg += 1.0 / np.log2(position + 1)

    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(ranked, relevant, k):
    # Average Precision for one user; mean over users = MAP
    top_k = ranked[:k]

    hits = 0
    precision_sum = 0.0
    for position, code in enumerate(top_k, start=1):
        if code in relevant:
            hits += 1
            precision_sum += hits / position

    denom = min(len(relevant), k)
    return precision_sum / denom if denom > 0 else 0.0
