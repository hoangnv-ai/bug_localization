"""
Evaluation metrics for Bug Localization:
  - Top-k Accuracy  (Hit@1, Hit@5, Hit@10)
  - Mean Reciprocal Rank (MRR)
  - Mean Average Precision (MAP)
"""

import torch
import numpy as np
from typing import List, Dict


def top_k_accuracy(scores: torch.Tensor, labels: torch.Tensor, k_list: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Args:
        scores : [N_report, N_file]  predicted scores (higher = more likely buggy)
        labels : [N_report, N_file]  ground-truth binary matrix
    Returns dict: {'hit@1': x, 'hit@5': y, ...}
    """
    results = {}
    N = scores.size(0)
    ranked = torch.argsort(scores, dim=1, descending=True)  # [N, M]

    for k in k_list:
        top_k_files = ranked[:, :k]   # [N, k]
        hits = 0
        for i in range(N):
            top_k_labels = labels[i][top_k_files[i]]   # [k]
            if top_k_labels.sum().item() > 0:
                hits += 1
        results[f"hit@{k}"] = hits / N

    return results


def mean_reciprocal_rank(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """
    MRR: average of 1/rank of first relevant file per report.
    """
    ranked = torch.argsort(scores, dim=1, descending=True)   # [N, M]
    N = scores.size(0)
    rr_sum = 0.0
    for i in range(N):
        for rank, file_idx in enumerate(ranked[i].tolist(), start=1):
            if labels[i][file_idx].item() == 1:
                rr_sum += 1.0 / rank
                break
    return rr_sum / N


def average_precision(ranked_labels: torch.Tensor) -> float:
    """Average Precision for a single query."""
    precisions, relevant = [], 0
    for k, lbl in enumerate(ranked_labels.tolist(), start=1):
        if lbl == 1:
            relevant += 1
            precisions.append(relevant / k)
    return sum(precisions) / relevant if relevant > 0 else 0.0


def mean_average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """MAP across all reports."""
    ranked = torch.argsort(scores, dim=1, descending=True)
    N = scores.size(0)
    ap_sum = 0.0
    for i in range(N):
        ranked_labels = labels[i][ranked[i]]
        ap_sum += average_precision(ranked_labels)
    return ap_sum / N


def evaluate(scores: torch.Tensor, labels: torch.Tensor, k_list: List[int] = [1, 5, 10]) -> Dict[str, float]:
    """
    Full evaluation suite.
    """
    metrics = {}
    metrics.update(top_k_accuracy(scores, labels, k_list))
    metrics["mrr"] = mean_reciprocal_rank(scores, labels)
    metrics["map"] = mean_average_precision(scores, labels)
    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = ""):
    pad = f"[{prefix}] " if prefix else ""
    print(f"{pad}" + " | ".join(f"{k}: {v:.4f}" for k, v in sorted(metrics.items())))
