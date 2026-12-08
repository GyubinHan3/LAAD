"""Anomaly detection evaluator."""

import os
import json
import logging
from typing import Dict, List, Tuple, Optional
import numpy as np
from pathlib import Path

from .metrics import SegmentationMetrics, calculate_metrics

logger = logging.getLogger(__name__)


class AnomalyEvaluator:
    """Evaluate anomaly detection performance."""
    
    def __init__(self, output_dir: str = "./evaluation_results"):
        """
        Initialize evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def evaluate_single(
        self,
        predicted_mask: np.ndarray,
        ground_truth_mask: np.ndarray,
        image_path: Optional[str] = None,
    ) -> SegmentationMetrics:
        """
        Evaluate a single prediction.
        
        Args:
            predicted_mask: Predicted binary mask
            ground_truth_mask: Ground truth binary mask
            image_path: Optional path to the image
            
        Returns:
            SegmentationMetrics object
        """
        metrics = calculate_metrics(predicted_mask, ground_truth_mask)
        
        # Log results
        logger.info(f"Evaluation for {image_path if image_path else 'image'}:")
        logger.info(f"  IoU: {metrics.iou:.3f}")
        logger.info(f"  Dice: {metrics.dice:.3f}")
        logger.info(f"  F1: {metrics.f1_score:.3f}")
        
        return metrics
    
    def evaluate_batch(
        self,
        predictions: Dict[str, np.ndarray],
        ground_truths: Dict[str, np.ndarray],
    ) -> Dict[str, SegmentationMetrics]:
        """
        Evaluate a batch of predictions.
        
        Args:
            predictions: Dictionary mapping image paths to predicted masks
            ground_truths: Dictionary mapping image paths to ground truth masks
            
        Returns:
            Dictionary of metrics for each image
        """
        results = {}
        
        for image_path, pred_mask in predictions.items():
            if image_path in ground_truths:
                gt_mask = ground_truths[image_path]
                metrics = self.evaluate_single(pred_mask, gt_mask, image_path)
                results[image_path] = metrics
            else:
                logger.warning(f"No ground truth found for {image_path}")
        
        return results
    
    def save_results(
        self,
        results: Dict[str, SegmentationMetrics],
        filename: str = "evaluation_results.json",
    ):
        """
        Save evaluation results to JSON.
        
        Args:
            results: Dictionary of metrics
            filename: Output filename
        """
        # Convert to serializable format
        serializable_results = {}
        for image_path, metrics in results.items():
            serializable_results[image_path] = {
                'iou': float(metrics.iou),
                'dice': float(metrics.dice),
                'precision': float(metrics.precision),
                'recall': float(metrics.recall),
                'f1_score': float(metrics.f1_score),
                'auroc': float(metrics.auroc),
                'auprc': float(metrics.auprc),
                'pixel_accuracy': float(metrics.pixel_accuracy),
            }
        
        output_path = self.output_dir / filename
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Results saved to {output_path}")
    
    def compute_average_metrics(
        self,
        results: Dict[str, SegmentationMetrics],
    ) -> Dict[str, float]:
        """
        Compute average metrics across all results.
        
        Args:
            results: Dictionary of metrics
            
        Returns:
            Dictionary of average metrics
        """
        if not results:
            return {}
        
        # Collect all metrics
        all_metrics = {
            'iou': [],
            'dice': [],
            'precision': [],
            'recall': [],
            'f1_score': [],
            'auroc': [],
            'auprc': [],
            'pixel_accuracy': [],
        }
        
        for metrics in results.values():
            for key in all_metrics:
                value = getattr(metrics, key)
                if value is not None:
                    all_metrics[key].append(value)
        
        # Compute averages
        avg_metrics = {}
        for key, values in all_metrics.items():
            if values:
                avg_metrics[f"avg_{key}"] = float(np.mean(values))
                avg_metrics[f"std_{key}"] = float(np.std(values))
        
        return avg_metrics