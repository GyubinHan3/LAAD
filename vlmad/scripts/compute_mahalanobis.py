#!/usr/bin/env python3
"""Compute Mahalanobis Distance for anomaly detection on classification results.

This script implements the same MD-based anomaly detection as in the clustering
approach, using Ledoit-Wolf shrinkage covariance estimation.
"""

import argparse
from typing import Tuple
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_curve, auc
import os


def fit_inverse_cov_shrinkage(train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (μ, Σ⁻¹) using Ledoit-Wolf shrinkage on the normal train set.
    
    Args:
        train: Training data array (n_samples, n_features)
        
    Returns:
        Tuple of (mean, inverse_covariance)
    """
    lw = LedoitWolf().fit(train)
    mu = lw.location_
    VI = np.linalg.inv(lw.covariance_)
    return mu, VI


def mahalanobis_squared(X: np.ndarray, mu: np.ndarray, VI: np.ndarray) -> np.ndarray:
    """Compute squared Mahalanobis distance for each row in X.
    
    Args:
        X: Data array (n_samples, n_features)
        mu: Mean vector
        VI: Inverse covariance matrix
        
    Returns:
        Array of squared distances
    """
    diff = X - mu
    return np.einsum("ij,jk,ik->i", diff, VI, diff)


def calculate_metrics(df: pd.DataFrame) -> Tuple[float, float, float, float, float]:
    """Calculate classification metrics.
    
    Args:
        df: DataFrame with 'label' and 'is_anomaly' columns
        
    Returns:
        Tuple of (precision, recall, f1, accuracy, auroc)
    """
    true_anomalies = df["label"] == "anomaly"
    predicted_anomalies = df["is_anomaly"]
    
    tp = (true_anomalies & predicted_anomalies).sum()
    fp = (~true_anomalies & predicted_anomalies).sum()
    fn = (true_anomalies & ~predicted_anomalies).sum()
    tn = (~true_anomalies & ~predicted_anomalies).sum()
    
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(df) if len(df) else 0.0
    
    # Calculate AUROC using continuous scores
    if "mahala_d2" in df.columns:
        y_true_binary = (df["label"] == "anomaly").astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, df["mahala_d2"])
        auroc = auc(fpr, tpr)
    else:
        auroc = 0.0
    
    return precision, recall, f1, accuracy, auroc


def print_confusion_matrix(df: pd.DataFrame) -> None:
    """Print confusion matrix."""
    true_anomalies = df["label"] == "anomaly"
    predicted_anomalies = df["is_anomaly"]
    
    tp = (true_anomalies & predicted_anomalies).sum()
    fp = (~true_anomalies & predicted_anomalies).sum()
    fn = (true_anomalies & ~predicted_anomalies).sum()
    tn = (~true_anomalies & ~predicted_anomalies).sum()
    
    print("\nConfusion Matrix:")
    print(f"{'':15} | {'Predicted Normal':15} | {'Predicted Anomaly':15}")
    print(f"{'-'*15}-+-{'-'*15}-+-{'-'*15}")
    print(f"{'True Normal':15} | {tn:15} | {fp:15}")
    print(f"{'True Anomaly':15} | {fn:15} | {tp:15}")


def main():
    parser = argparse.ArgumentParser(description="Compute Mahalanobis Distance for anomaly detection")
    parser.add_argument("--train", "-tr", required=True, 
                        help="CSV file with normal training samples")
    parser.add_argument("--test", "-te", required=True,
                        help="CSV file with test samples to score")
    parser.add_argument("--output", "-o", required=True,
                        help="Path for the output CSV with scores")
    parser.add_argument("--alpha", "-a", type=float, default=0.999,
                        help="Tail probability for χ² threshold (default: 0.999)")
    parser.add_argument("--sample-size", "-s", type=int, default=None,
                        help="Randomly subsample this many normals for training")
    parser.add_argument("--preempt-if-good-highest", action="store_true",
                        help="Mark as normal if Good_logit is the highest")
    parser.add_argument("--exclude-columns", "-ec", nargs='+', type=str, default=None,
                        help="Columns to exclude from MD calculation")
    parser.add_argument("--use-scalar-features", action="store_true",
                        help="Include scalar features (MSP, Energy, Logit_gap) in MD calculation")
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading data...")
    df_train = pd.read_csv(args.train)
    df_test = pd.read_csv(args.test)
    
    # Determine feature columns
    exclude_cols = ["label", "ImagePath"]
    if args.exclude_columns:
        exclude_cols.extend(args.exclude_columns)
    
    # By default, use only logit columns (not scalar features)
    if args.use_scalar_features:
        feature_cols = [col for col in df_train.columns if col not in exclude_cols]
    else:
        # Exclude scalar features
        scalar_features = ["MSP", "Energy", "Logit_gap"]
        exclude_cols.extend(scalar_features)
        feature_cols = [col for col in df_train.columns if col not in exclude_cols]
    
    print(f"Using features: {feature_cols}")
    
    # Extract feature arrays
    X_train = df_train[feature_cols].astype(float).to_numpy()
    X_test = df_test[feature_cols].astype(float).to_numpy()
    
    # Handle NaN values
    if np.any(np.isnan(X_train)):
        print("Warning: NaN values found in training data, replacing with column means")
        col_means = np.nanmean(X_train, axis=0)
        for i in range(X_train.shape[1]):
            X_train[np.isnan(X_train[:, i]), i] = col_means[i]
    
    if np.any(np.isnan(X_test)):
        print("Warning: NaN values found in test data, replacing with training column means")
        col_means = np.nanmean(X_train, axis=0)
        for i in range(X_test.shape[1]):
            X_test[np.isnan(X_test[:, i]), i] = col_means[i]
    
    # Optionally subsample training data
    if args.sample_size and args.sample_size < len(X_train):
        idx = np.random.choice(len(X_train), size=args.sample_size, replace=False)
        X_train = X_train[idx]
        print(f"Using {args.sample_size} / {len(df_train)} normal samples for training")
    
    # Fit model
    print("Fitting Mahalanobis model...")
    mu, VI = fit_inverse_cov_shrinkage(X_train)
    
    # Compute distances
    d2 = mahalanobis_squared(X_test, mu, VI)
    
    # Determine threshold
    chi_thresh = chi2.ppf(args.alpha, df=len(feature_cols))
    
    # Create output dataframe
    df_out = df_test.copy()
    df_out["mahala_d2"] = d2
    df_out["is_anomaly"] = d2 > chi_thresh
    
    # Apply preemption rule if requested
    if args.preempt_if_good_highest:
        if 'Good_logit' in df_out.columns and 'Good_logit' in feature_cols:
            # Find rows where Good_logit is highest among logit columns
            logit_cols = [col for col in feature_cols if col.endswith('_logit')]
            if logit_cols:
                is_good_highest = df_out[logit_cols].idxmax(axis=1) == 'Good_logit'
                anomalies_to_preempt = df_out["is_anomaly"] & is_good_highest
                num_preempted = anomalies_to_preempt.sum()
                
                if num_preempted > 0:
                    df_out.loc[anomalies_to_preempt, "is_anomaly"] = False
                    print(f"Preempted {num_preempted} samples where Good_logit was highest")
    
    # Save results
    df_out.to_csv(args.output, index=False)
    print(f"\n✓ Saved results to {args.output}")
    print(f"  α = {args.alpha} → χ²({len(feature_cols)}) threshold = {chi_thresh:.4f}")
    print(f"  Anomalies detected: {df_out['is_anomaly'].sum()} / {len(df_out)}")
    
    # Calculate metrics if labels available
    if "label" in df_out.columns:
        precision, recall, f1, accuracy, auroc = calculate_metrics(df_out)
        print(f"\nMetrics:")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AUROC: {auroc:.4f}")
        print_confusion_matrix(df_out)


if __name__ == "__main__":
    main()