#!/usr/bin/env python3
"""
mahalanobis_test_shrinkage.py
-----------------------------
• **Shrinkage Mahalanobis**: fit the mean (μ) and a shrinkage‑regularised
  covariance (Ledoit‑Wolf) Σˆ on a TRAIN CSV that holds *normal* samples
  (as few as 2‑4 rows is OK).
• Compute the squared Mahalanobis distance D² for every row in a TEST CSV.
• Flag a sample as anomalous when D² exceeds the χ²α,df threshold
  (default α = 0.999, df = 6 because we have exactly six logits).


Extra columns (e.g. ground‑truth *label*) are preserved and passed through.

Dependencies
------------
  pip install pandas numpy scipy scikit-learn
"""

import argparse
from typing import Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.covariance import LedoitWolf
import random
from sklearn.metrics import roc_curve, auc
random.seed(42)
np.random.seed(42)

# -----------------------------------------------------------------------------
#                               Core utilities
# -----------------------------------------------------------------------------

def fit_inverse_cov_shrinkage(train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (μ, Σ⁻¹) using Ledoit‑Wolf shrinkage on the *normal* train set.

    Ledoit‑Wolf guarantees a positive‑definite Σˆ even when n < p, which
    is exactly our "tiny n" scenario (2‑4 samples, p = 6).
    """
    lw = LedoitWolf().fit(train)              # estimates both μ and Σˆ
    mu = lw.location_                         # shape (6,)
    VI = np.linalg.inv(lw.covariance_)        # Σˆ⁻¹
    return mu, VI


def mahalanobis_squared(X: np.ndarray, mu: np.ndarray, VI: np.ndarray) -> np.ndarray:
    """Vectorised computation of D² for every row in *X* given μ and Σ⁻¹."""
    diff = X - mu
    # efficient quadratic form using Einstein summation
    return np.einsum("ij,jk,ik->i", diff, VI, diff)


def calculate_metrics(df: pd.DataFrame) -> Tuple[float, float, float, float]:
    """Return precision, recall, F1 score, accuracy (expects ground‑truth `label`)."""
    true_anomalies = df["label"] == "anomaly"
    predicted_anomalies = df["is_anomaly"]

    tp = (true_anomalies & predicted_anomalies).sum()
    fp = (~true_anomalies & predicted_anomalies).sum()
    fn = (true_anomalies & ~predicted_anomalies).sum()
    tn = (~true_anomalies & ~predicted_anomalies).sum()

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy  = (tp + tn) / len(df) if len(df) else 0.0
    return precision, recall, f1, accuracy


def print_confusion_matrix(df: pd.DataFrame) -> None:
    true_anomalies      = df["label"] == "anomaly"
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

# -----------------------------------------------------------------------------
#                                    Main
# -----------------------------------------------------------------------------

def main(train_csv: str, test_csv: str, csv_out: str, alpha: float = 0.999, sample_size: int | None = None, preempt_if_good_highest: bool = False, exclude_columns: list[str] | None = None) -> None:
    # 1. ------------------------------------------------------------------ Load
    df_train = pd.read_csv(train_csv)
    df_test  = pd.read_csv(test_csv)

    if exclude_columns is not None:
        logit_cols = [col for col in df_train.columns if col not in ["label", "ImagePath", *exclude_columns]]
    else:
        logit_cols = [col for col in df_train.columns if col not in ["label", "ImagePath"]]
    print(logit_cols)
    X_train = df_train[logit_cols].astype(float).to_numpy()
    X_test  = df_test [logit_cols].astype(float).to_numpy()

    # Optionally subsample the train set (useful when the file has many normals
    # but you want to mimic a tiny‑n scenario).
    if sample_size is not None and sample_size < len(X_train):
        idx = np.random.choice(len(X_train), size=sample_size, replace=False)
        X_train = X_train[idx]
        print(f"Using a random subset of {sample_size} / {len(df_train)} normals for fitting Σˆ.")

    # 2. ----------------------------------------------------------- Fit μ, Σ⁻¹
    mu, VI = fit_inverse_cov_shrinkage(X_train)

    # 3. -------------------------------- Square Mahalanobis distance per sample
    d2 = mahalanobis_squared(X_test, mu, VI)

    # 4. -------------------------------- χ² threshold & anomaly flag
    chi_thresh = chi2.ppf(alpha, df=len(logit_cols))

    df_out = df_test.copy()
    df_out["mahala_d2"]  = d2
    df_out["is_anomaly"] = d2 > chi_thresh

    if preempt_if_good_highest:
        # 'logit_cols' is derived from df_train.columns. We need 'Good_logit' in df_test (df_out) as well.
        if 'Good_logit' in df_out.columns and 'Good_logit' in logit_cols:
            is_good_logit_max = df_out[logit_cols].idxmax(axis=1) == 'Good_logit'
            
            anomalies_to_preempt = df_out["is_anomaly"] & is_good_logit_max
            num_preempted = anomalies_to_preempt.sum()
            
            if num_preempted > 0:
                df_out.loc[anomalies_to_preempt, "is_anomaly"] = False
                print(f"  Preemptively marked {num_preempted} initially anomalous samples as normal because Good_logit was highest.")
            elif is_good_logit_max.sum() > 0:
                 print(f"  Preemption rule: {is_good_logit_max.sum()} samples had Good_logit as highest, but none were initially flagged as anomalous by d2 threshold.")
        elif not ('Good_logit' in logit_cols):
             print("  Warning: --preempt_if_good_highest was set, but 'Good_logit' was not found in the logit columns (derived from train.csv). No preemption applied.")
        else: # 'Good_logit' in logit_cols but not in df_out.columns
             print("  Warning: --preempt_if_good_highest was set, but 'Good_logit' column not found in the test data. No preemption applied.")

    df_out.to_csv(csv_out, index=False)
    print(
        f"✓ Saved {csv_out}\n"
        f"  α = {alpha} → χ²₍{len(logit_cols)}₎ threshold = {chi_thresh:.4f}\n"
        f"  Anomalies flagged: {df_out['is_anomaly'].sum()} / {len(df_out)}"
    )

    # 5. ------------------------------ Optional metrics (needs ground‑truth)
    if "label" in df_out.columns:
        precision, recall, f1, acc = calculate_metrics(df_out)
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, Accuracy: {acc:.4f}")
        print_confusion_matrix(df_out)
    else:
        print("(Ground‑truth column 'label' not found → metrics skipped.)")

    # calculate AUROC
    # Convert string labels to binary for roc_curve function
    y_true_binary = (df_out["label"] == "anomaly").astype(int)
    fpr, tpr, thresholds = roc_curve(y_true_binary, df_out["is_anomaly"])
    auroc = auc(fpr, tpr)
    print(f"AUROC: {auroc:.4f}")

# -----------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shrinkage Mahalanobis χ² OOD detector")
    parser.add_argument("--train",  "-tr", required=True, help="CSV of normal training samples")
    parser.add_argument("--test",   "-te", required=True, help="CSV of test samples to score")
    parser.add_argument("--output", "-o",  required=True, help="Path for the scored CSV")
    parser.add_argument("--alpha",  "-a",  type=float, default=0.999,
                        help="Tail probability for χ² threshold (default: 0.999)")
    parser.add_argument("--sample_size", "-s", type=int, default=None,
                        help="Randomly subsample this many normals to fit Σˆ (optional)")
    parser.add_argument("--preempt_if_good_highest", action="store_true",
                        help="Preemptively mark as normal if Good_logit is the highest logit.")
    parser.add_argument("--exclude_columns", "-ec", nargs='+', type=str, default=None,
                        help="Exclude these columns from the output CSV.")
    args = parser.parse_args()

    main(args.train, args.test, args.output, args.alpha, args.sample_size, args.preempt_if_good_highest, args.exclude_columns)
