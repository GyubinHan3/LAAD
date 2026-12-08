"""Evaluation metrics for anomaly segmentation."""

from dataclasses import dataclass
from typing import Tuple, Optional
import numpy as np
from sklearn.metrics import (
    precision_recall_curve,
    auc,
    roc_auc_score,
    jaccard_score,
)


@dataclass
class SegmentationMetrics:
    """Metrics for evaluating segmentation quality."""

    iou: float
    dice: float
    precision: float
    recall: float
    f1_score: float
    auroc: float
    auprc: float
    pixel_accuracy: float


def calculate_metrics(
    predicted_mask: np.ndarray,
    ground_truth_mask: np.ndarray,
    threshold: float = 0.5,
    mask_range: str = "auto",
) -> SegmentationMetrics:
    """
    Calculate segmentation metrics.

    Args:
        predicted_mask: Predicted mask (soft [0,1] or binary [0,255])
        ground_truth_mask: Ground truth mask (soft [0,1] or binary [0,255])
        threshold: Threshold for binarization. For [0,1] range use 0.5, for [0,255] use 127.
        mask_range: Expected mask range - "auto" (detect), "soft" ([0,1]), or "binary" ([0,255])

    Returns:
        SegmentationMetrics object
    """
    # Detect mask range if auto
    if mask_range == "auto":
        pred_max = predicted_mask.max()
        gt_max = ground_truth_mask.max()
        # If max value > 1, assume [0, 255] range
        is_255_range = pred_max > 1.0 or gt_max > 1.0
    else:
        is_255_range = mask_range == "binary"

    # Normalize to [0, 1] if needed
    if is_255_range:
        pred_continuous = predicted_mask.astype(np.float32) / 255.0
        gt_continuous = ground_truth_mask.astype(np.float32) / 255.0
        # Also normalize threshold if it's in [0, 255] range
        if threshold > 1.0:
            threshold = threshold / 255.0
    else:
        pred_continuous = predicted_mask.astype(np.float32)
        gt_continuous = ground_truth_mask.astype(np.float32)

    # Convert to binary for binary metrics
    pred_binary = (pred_continuous > threshold).astype(np.float32)
    gt_binary = (gt_continuous > threshold).astype(np.float32)

    # Flatten for metrics calculation
    pred_flat = pred_binary.flatten()
    gt_flat = gt_binary.flatten()

    # Calculate basic metrics
    metrics = calculate_binary_metrics(pred_flat, gt_flat)

    # Calculate AUROC and AUPRC using continuous values
    try:
        pred_continuous_flat = pred_continuous.flatten()
        gt_binary_flat = gt_flat  # GT should be binary for AUROC

        # Check if there's variation in GT (AUROC needs both classes)
        if len(np.unique(gt_binary_flat)) > 1:
            auroc = roc_auc_score(gt_binary_flat, pred_continuous_flat)
            precision_curve, recall_curve, _ = precision_recall_curve(
                gt_binary_flat, pred_continuous_flat
            )
            auprc = auc(recall_curve, precision_curve)
        else:
            auroc = 0.0
            auprc = 0.0
    except Exception:
        auroc = 0.0
        auprc = 0.0

    return SegmentationMetrics(
        iou=metrics[0],
        dice=metrics[1],
        precision=metrics[2],
        recall=metrics[3],
        f1_score=metrics[4],
        auroc=auroc,
        auprc=auprc,
        pixel_accuracy=metrics[5],
    )


def _normalize_mask(mask: np.ndarray) -> np.ndarray:
    """
    Normalize mask to [0, 1] range.

    Auto-detects whether mask is in [0, 255] (legacy) or [0, 1] (soft) format.

    Args:
        mask: Input mask array

    Returns:
        Normalized mask in [0, 1] range
    """
    mask = mask.astype(np.float32)
    max_val = mask.max()

    if max_val <= 0:
        return mask  # All zeros, nothing to normalize
    elif max_val > 1.0:
        # Legacy [0, 255] format - normalize to [0, 1]
        return mask / 255.0
    else:
        # Already in [0, 1] format
        return mask


def calculate_binary_metrics(
    pred_flat: np.ndarray,
    gt_flat: np.ndarray,
) -> Tuple[float, float, float, float, float, float]:
    """
    Calculate binary segmentation metrics.

    Args:
        pred_flat: Flattened predicted binary mask
        gt_flat: Flattened ground truth binary mask

    Returns:
        Tuple of (iou, dice, precision, recall, f1, pixel_accuracy)
    """
    # Calculate intersection and union
    intersection = np.logical_and(pred_flat, gt_flat).sum()
    union = np.logical_or(pred_flat, gt_flat).sum()

    # IoU (Jaccard)
    iou = intersection / (union + 1e-8)

    # Dice coefficient
    dice = 2 * intersection / (pred_flat.sum() + gt_flat.sum() + 1e-8)

    # Precision, Recall, F1
    tp = intersection
    fp = pred_flat.sum() - intersection
    fn = gt_flat.sum() - intersection
    tn = np.logical_and(1 - pred_flat, 1 - gt_flat).sum()

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * precision * recall / (precision + recall + 1e-8)

    # Pixel accuracy
    pixel_accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    return iou, dice, precision, recall, f1_score, pixel_accuracy


def calculate_image_level_metrics(
    anomaly_scores: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """
    Calculate image-level anomaly detection metrics.

    Args:
        anomaly_scores: Array of anomaly scores per image
        labels: Binary labels (0: normal, 1: anomaly)

    Returns:
        Dictionary of metrics
    """
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
    )

    # Find optimal threshold
    best_threshold = find_optimal_threshold(anomaly_scores, labels)

    # Binarize predictions
    predictions = (anomaly_scores > best_threshold).astype(int)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions),
        "recall": recall_score(labels, predictions),
        "f1_score": f1_score(labels, predictions),
        "auroc": roc_auc_score(labels, anomaly_scores),
        "optimal_threshold": best_threshold,
    }


def find_optimal_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    metric: str = "f1",
) -> float:
    """
    Find optimal threshold for binary classification.

    Args:
        scores: Anomaly scores
        labels: Binary labels
        metric: Metric to optimize ('f1', 'accuracy', 'youden')

    Returns:
        Optimal threshold
    """
    from sklearn.metrics import f1_score, accuracy_score

    thresholds = np.unique(scores)
    best_score = -1
    best_threshold = 0

    for threshold in thresholds:
        predictions = (scores > threshold).astype(int)

        if metric == "f1":
            score = f1_score(labels, predictions)
        elif metric == "accuracy":
            score = accuracy_score(labels, predictions)
        elif metric == "youden":
            # Youden's J statistic
            tp = np.sum((predictions == 1) & (labels == 1))
            tn = np.sum((predictions == 0) & (labels == 0))
            fp = np.sum((predictions == 1) & (labels == 0))
            fn = np.sum((predictions == 0) & (labels == 1))

            sensitivity = tp / (tp + fn + 1e-8)
            specificity = tn / (tn + fp + 1e-8)
            score = sensitivity + specificity - 1
        else:
            raise ValueError(f"Unknown metric: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold
