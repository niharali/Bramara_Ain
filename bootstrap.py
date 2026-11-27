"""Paired participant/record bootstrap for ranking statistics with ties."""
import numpy as np

def weighted_rank_stats(scores, labels, weights):
    """Vectorized equivalent of AUROC and average precision for integer patient weights."""
    order = np.argsort(-scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    counts = np.add.reduceat(weights[:, order], starts, axis=1)
    positives = np.add.reduceat(weights[:, order] * labels[order], starts, axis=1)
    negatives = counts - positives
    cumulative_positives = positives.cumsum(axis=1)
    cumulative_counts = counts.cumsum(axis=1)
    precision = np.divide(cumulative_positives, cumulative_counts, where=cumulative_counts > 0,
                          out=np.zeros(cumulative_counts.shape, dtype=float))
    positive_totals = positives.sum(axis=1)
    negative_totals = negatives.sum(axis=1)
    ap = (positives * precision).sum(axis=1) / positive_totals
    lower_negatives = negative_totals[:, None] - negatives.cumsum(axis=1)
    auroc = (positives * (lower_negatives + 0.5 * negatives)).sum(axis=1) / (
        positive_totals * negative_totals)
    return np.column_stack((ap, auroc))


