"""Standard 3D connectomics segmentation metrics on an explicit nonzero-GT mask.

Implements Adapted Rand Error (ARE, Eq. 13) using distinct voxel pairs and
Variation of Information (VI = VI_split + VI_merge in bits, Eq. 14).
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional
import numpy as np

try:
    from scipy import sparse as _scipy_sparse
except ImportError:  # pragma: no cover
    _scipy_sparse = None


def _contingency_counts(gt_flat: np.ndarray, pred_flat: np.ndarray):
    """Return (gt_sizes, pred_sizes, intersection_counts, row_indices, col_indices)."""
    _, gt_inv = np.unique(gt_flat, return_inverse=True)
    _, pred_inv = np.unique(pred_flat, return_inverse=True)
    n_gt = int(gt_inv.max()) + 1
    n_pred = int(pred_inv.max()) + 1
    n_vox = len(gt_flat)

    if _scipy_sparse is not None:
        mat = _scipy_sparse.csr_matrix(
            (np.ones(n_vox, dtype=np.float64), (gt_inv, pred_inv)),
            shape=(n_gt, n_pred),
        )
        gt_sizes = np.asarray(mat.sum(axis=1)).ravel()
        pred_sizes = np.asarray(mat.sum(axis=0)).ravel()
        intersections = mat.data.astype(np.float64, copy=False)
        rows = np.repeat(np.arange(n_gt), np.diff(mat.indptr))
        cols = mat.indices
        return gt_sizes, pred_sizes, intersections, rows, cols

    # Pure-NumPy fallback (exact, zero SciPy dependency)
    gt_sizes = np.bincount(gt_inv, minlength=n_gt).astype(np.float64)
    pred_sizes = np.bincount(pred_inv, minlength=n_pred).astype(np.float64)
    keys = gt_inv.astype(np.uint64) * np.uint64(n_pred) + pred_inv.astype(np.uint64)
    uniq_keys, counts = np.unique(keys, return_counts=True)
    rows = (uniq_keys // np.uint64(n_pred)).astype(np.int64)
    cols = (uniq_keys % np.uint64(n_pred)).astype(np.int64)
    return gt_sizes, pred_sizes, counts.astype(np.float64), rows, cols


def evaluate_segmentation(
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    *,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute ARE (distinct pairs) and VI (split, merge, total in bits).

    By default, voxels with ``ground_truth == 0`` are excluded (Section 4.3).
    """
    gt = np.asarray(ground_truth)
    pred = np.asarray(prediction)
    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: ground_truth {gt.shape} vs prediction {pred.shape}")

    if valid_mask is None:
        mask = gt != 0
    else:
        mask = np.asarray(valid_mask, dtype=bool)
        if mask.shape != gt.shape:
            raise ValueError(f"Mask shape mismatch: {mask.shape} vs {gt.shape}")

    n_eval = int(np.count_nonzero(mask))
    if n_eval == 0:
        raise ValueError("No valid voxels selected for evaluation")

    gt_flat = gt[mask].ravel()
    pred_flat = pred[mask].ravel()
    gt_sizes, pred_sizes, inter, rows, cols = _contingency_counts(gt_flat, pred_flat)

    # Distinct ordered voxel pairs f(n) = n * (n - 1) (Eq. 13)
    joint_pairs = float(np.sum(inter * (inter - 1.0)))
    gt_pairs = float(np.sum(gt_sizes * (gt_sizes - 1.0)))
    pred_pairs = float(np.sum(pred_sizes * (pred_sizes - 1.0)))
    denom = gt_pairs + pred_pairs
    are = float(1.0 - 2.0 * joint_pairs / denom) if denom > 0.0 else 0.0

    # Conditional entropies in bits (Eq. 14)
    p_ij = inter / float(n_eval)
    vi_split = float(np.sum(p_ij * np.log2(gt_sizes[rows] / inter)))
    vi_merge = float(np.sum(p_ij * np.log2(pred_sizes[cols] / inter)))
    vi_total = vi_split + vi_merge

    return {
        "are": are,
        "vi_total": vi_total,
        "vi_split": vi_split,
        "vi_merge": vi_merge,
        "evaluated_voxels": float(n_eval),
        "n_gt_instances": float(len(gt_sizes)),
        "n_pred_clusters": float(len(pred_sizes)),
    }


def compute_max_regret(
    scores_by_method: Mapping[str, Mapping[str, float]],
) -> Dict[str, float]:
    """Compute maximum per-volume gap (max regret, Eq. 15) across a set of methods."""
    methods = list(scores_by_method.keys())
    if not methods:
        return {}
    volumes = sorted({v for m in methods for v in scores_by_method[m].keys()})
    best_per_vol = {
        v: min(float(scores_by_method[m][v]) for m in methods)
        for v in volumes
    }
    return {
        m: max(float(scores_by_method[m][v]) - best_per_vol[v] for v in volumes)
        for m in methods
    }
