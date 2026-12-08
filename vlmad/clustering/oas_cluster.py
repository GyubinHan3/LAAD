import argparse
from typing import Tuple # Added for consistency with MD_cluster.py, may be used later
from sklearn.covariance import OAS
from scipy.stats import chi2
import numpy as np, pandas as pd
from sklearn.metrics import roc_curve, auc # Added for AUROC calculation
from tqdm import tqdm

# Placeholder for metrics functions, will be adapted from MD_cluster.py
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


def main(train_csv: str, test_csv: str, csv_out: str, alpha: float = 0.999, sample_size: int | None = None, preempt_if_good_highest: bool = False, exclude_columns: list[str] | None = None, seed: int = 42) -> None:
    np.random.seed(seed)

    # 1. Load data
    df_train = pd.read_csv(train_csv)
    df_test  = pd.read_csv(test_csv)
    if exclude_columns is not None:
        feat_cols = [col for col in df_train.columns if col not in ["label", "ImagePath", *exclude_columns]]
    else:
        feat_cols = [col for col in df_train.columns if col not in ["label", "ImagePath"]]
    # Ensure only specified feat_cols are used, and they exist in the dataframes
    # For training, we only need the feat_cols
    X_train = df_train[feat_cols].astype(float).to_numpy()
    
    # For testing, we also work with feat_cols, but keep other columns for output
    X_test = df_test[feat_cols].astype(float).to_numpy()

    # Optionally subsample the train set (useful when the file has many normals
    # but you want to mimic a tiny‑n scenario).
    if sample_size is not None and sample_size < len(X_train):
        idx = np.random.choice(len(X_train), size=sample_size, replace=False)
        X_train = X_train[idx]
        print(f"Using a random subset of {sample_size} / {len(df_train)} normals for fitting Σˆ.")

    # 2. Fit OAS model
    oas = OAS(store_precision=True).fit(X_train)
    
    # Option: before calculation, preemtively filter out normals if good_logit is the highest among all logits
    

    # 3. Calculate Mahalanobis distance
    # The OAS mahalanobis method can take the full X_test array
    d2 = oas.mahalanobis(X_test)

    # 4. Determine anomaly threshold
    cut = chi2.ppf(alpha, df=len(feat_cols))

    # 5. Flag anomalies
    df_out = df_test.copy()
    df_out["mahala_d2"] = d2
    df_out["is_anomaly"] = d2 > cut
    
    if preempt_if_good_highest:
        if 'Good_logit' in df_out.columns and 'Good_logit' in feat_cols:
            is_good_logit_max = df_out[feat_cols].idxmax(axis=1) == 'Good_logit'
            
            anomalies_to_preempt = df_out["is_anomaly"] & is_good_logit_max
            num_preempted = anomalies_to_preempt.sum()
            
            if num_preempted > 0:
                df_out.loc[anomalies_to_preempt, "is_anomaly"] = False
                print(f"  Preemptively marked {num_preempted} initially anomalous samples as normal because Good_logit was highest.")
            elif is_good_logit_max.sum() > 0:
                 print(f"  Preemption rule: {is_good_logit_max.sum()} samples had Good_logit as highest, but none were initially flagged as anomalous by d2 threshold.")
            # If Good_logit was never highest, no message specific to this condition is printed here.
        elif not ('Good_logit' in feat_cols):
             print("  Warning: --preempt_if_good_highest was set, but 'Good_logit' was not found in the feature columns (derived from train.csv). No preemption applied.")
        else: # 'Good_logit' in feat_cols but not in df_out.columns (less likely scenario)
             print("  Warning: --preempt_if_good_highest was set, but 'Good_logit' column not found in the test data. No preemption applied.")

    df_out.to_csv(csv_out, index=False)
    print(
        f"✓ Saved {csv_out}\n"
        f"  α = {alpha} → χ²_({len(feat_cols)}) threshold = {cut:.4f}\n"
        f"  Anomalies flagged: {df_out['is_anomaly'].sum()} / {len(df_out)}"
    )

    # 6. Optional metrics (needs ground‑truth 'label' column)
    if "label" in df_out.columns:
        precision, recall, f1, acc = calculate_metrics(df_out)
        print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, Accuracy: {acc:.4f}")
        print_confusion_matrix(df_out)
        
        # Calculate AUROC
        if "label" in df_out.columns: # Ensure label column exists for AUROC
            y_true_binary = (df_out["label"] == "anomaly").astype(int)
            # Ensure is_anomaly is boolean or float for roc_curve
            y_scores = df_out["mahala_d2"] # Using d2 scores for AUROC
            fpr, tpr, thresholds = roc_curve(y_true_binary, y_scores)
            auroc = auc(fpr, tpr)
            print(f"AUROC: {auroc:.4f}")
    else:
        print("(Ground‑truth column 'label' not found → metrics skipped.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OAS Mahalanobis χ² OOD detector")
    parser.add_argument("--train",  "-tr", required=True, help="CSV of normal training samples")
    parser.add_argument("--test",   "-te", required=True, help="CSV of test samples to score")
    parser.add_argument("--output", "-o",  required=True, help="Path for the scored CSV")
    parser.add_argument("--seed",   "-s",  type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--alpha",  "-a",  type=float, default=0.999,
                        help="Tail probability for χ² threshold (default: 0.999)")
    parser.add_argument("--sample_size", "-ss", type=int, default=None,
                        help="Number of training samples to use for fitting (default: None)")
    parser.add_argument("--preempt_if_good_highest", action="store_true",
                        help="Preemptively mark as normal if Good_logit is the highest logit.")
    parser.add_argument("--exclude_columns", "-ec", nargs='+', type=str, default=None,
                        help="Exclude these columns from the output CSV.")
    # Removed sample_size as OAS doesn't inherently use it like the LedoitWolf custom implementation
    # Add if needed for specific subsampling logic for OAS training
    args = parser.parse_args()

    main(args.train, args.test, args.output, args.alpha, args.sample_size, args.preempt_if_good_highest, args.exclude_columns, args.seed)