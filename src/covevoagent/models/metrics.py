import math
from typing import Dict, Iterable, Optional

import numpy as np
from scipy.stats import pearsonr, spearmanr


def safe_perplexity(loss_value: float, clip_max: float = 20.0) -> float:
    # exp(20) ~ 4.85e8, prevents float overflow for extreme losses.
    return float(math.exp(min(loss_value, clip_max)))


def metric_pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])


def metric_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    return float(spearmanr(y_true, y_pred)[0])


def metric_topk_enrichment(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_k: int = 100,
    positive_threshold: Optional[float] = None,
) -> float:
    if len(y_true) == 0:
        return float("nan")
    k = max(1, min(top_k, len(y_true)))
    order = np.argsort(-y_pred)
    top_true = y_true[order[:k]]

    if positive_threshold is None:
        # Continuous label default: enrichment of mean label in top-k vs global mean.
        global_mean = float(np.mean(y_true))
        top_mean = float(np.mean(top_true))
        if abs(global_mean) < 1e-12:
            return float("nan")
        return top_mean / global_mean

    # Binary-enrichment mode.
    positives = y_true >= positive_threshold
    top_pos_rate = float(np.mean(positives[order[:k]]))
    global_pos_rate = float(np.mean(positives))
    if global_pos_rate == 0.0:
        return float("nan")
    return top_pos_rate / global_pos_rate


def metric_ndcg(y_true: np.ndarray, y_pred: np.ndarray, k: Optional[int] = None) -> float:
    if len(y_true) == 0:
        return float("nan")
    if k is None:
        k = len(y_true)
    k = max(1, min(k, len(y_true)))

    order_pred = np.argsort(-y_pred)[:k]
    order_true = np.argsort(-y_true)[:k]

    gains_pred = (2.0 ** y_true[order_pred] - 1.0)
    gains_true = (2.0 ** y_true[order_true] - 1.0)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains_pred * discounts))
    idcg = float(np.sum(gains_true * discounts))
    if idcg == 0.0:
        return float("nan")
    return dcg / idcg


def summarize_regression_metrics(
    y_true: Iterable[float],
    y_pred: Iterable[float],
    top_k: int = 100,
) -> Dict[str, float]:
    y_true_arr = np.asarray(list(y_true), dtype=np.float64)
    y_pred_arr = np.asarray(list(y_pred), dtype=np.float64)
    metrics = {
        "spearman": metric_spearman(y_true_arr, y_pred_arr),
        "pearson": metric_pearson(y_true_arr, y_pred_arr),
        "top_k_enrichment": metric_topk_enrichment(y_true_arr, y_pred_arr, top_k=top_k),
        "ndcg": metric_ndcg(y_true_arr, y_pred_arr),
    }
    return metrics
