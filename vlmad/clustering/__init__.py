"""
Logit-based clustering pipeline for anomaly detection.

This module provides Mahalanobis distance and OAS-based anomaly classification
using model logit outputs. It forms the second half of the VLMAD pipeline,
working alongside attention-based detection.

Main Components:
- Mahalanobis distance clustering (md_cluster): Uses Ledoit-Wolf shrinkage
- OAS clustering (oas_cluster): Oracle Approximating Shrinkage estimator
- Inference utilities: Extract logits from model outputs
- Batch processing: Process multiple images efficiently

Example Usage:
    from vlmad.clustering.md_cluster import fit_inverse_cov_shrinkage, mahalanobis_squared

    # Fit on normal samples
    mu, VI = fit_inverse_cov_shrinkage(train_logits)

    # Compute distance for test samples
    distances = mahalanobis_squared(test_logits, mu, VI)
"""

from .md_cluster import fit_inverse_cov_shrinkage, mahalanobis_squared

__all__ = [
    "fit_inverse_cov_shrinkage",
    "mahalanobis_squared",
]
