"""Results visualization utilities."""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path


def plot_metrics(
    metrics_dict: Dict[str, float],
    title: str = "Evaluation Metrics",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot metrics as a bar chart.
    
    Args:
        metrics_dict: Dictionary of metric names and values
        title: Plot title
        save_path: Optional path to save the plot
    """
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot bars
    metrics = list(metrics_dict.keys())
    values = list(metrics_dict.values())
    
    bars = ax.bar(metrics, values)
    
    # Color bars based on value
    colors = plt.cm.RdYlGn([v for v in values])
    for bar, color in zip(bars, colors):
        bar.set_color(color)
    
    # Add value labels
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}',
                ha='center', va='bottom')
    
    # Styling
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title(title)
    plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_comparison_figure(
    results_list: List[Dict[str, float]],
    labels: List[str],
    metrics_to_plot: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Create comparison figure for multiple results.
    
    Args:
        results_list: List of metric dictionaries
        labels: Labels for each result set
        metrics_to_plot: Specific metrics to plot (None = all)
        save_path: Optional save path
    """
    if not results_list:
        return
    
    # Get metrics to plot
    if metrics_to_plot is None:
        metrics_to_plot = list(results_list[0].keys())
    
    # Create DataFrame
    data = []
    for label, results in zip(labels, results_list):
        for metric in metrics_to_plot:
            if metric in results:
                data.append({
                    'Model': label,
                    'Metric': metric,
                    'Value': results[metric]
                })
    
    df = pd.DataFrame(data)
    
    # Create plot
    plt.figure(figsize=(12, 6))
    sns.barplot(data=df, x='Metric', y='Value', hue='Model')
    
    plt.title('Model Comparison')
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0, 1.1)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def create_evaluation_report(
    all_summaries: Dict,
    output_dir: str,
) -> None:
    """
    Create comprehensive evaluation report with visualizations.
    
    Args:
        all_summaries: Dictionary of evaluation summaries
        output_dir: Output directory for report
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect metrics data
    metrics_data = []
    
    for category, summary in all_summaries.items():
        for defect_type, metrics in summary.get('summary_metrics', {}).items():
            if metrics:
                metrics_data.append({
                    'category': category,
                    'defect_type': defect_type,
                    **metrics
                })
    
    if not metrics_data:
        print("No metrics data to generate report")
        return
    
    # Create DataFrame
    df = pd.DataFrame(metrics_data)
    
    # Save to CSV
    df.to_csv(output_dir / "metrics_summary.csv", index=False)
    
    # Create visualizations
    metrics_to_plot = ['iou', 'dice', 'f1_score', 'precision', 'recall', 'auroc']
    
    # 1. Box plots by category
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics_to_plot):
        if metric in df.columns:
            ax = axes[idx]
            df.boxplot(column=metric, by='category', ax=ax)
            ax.set_title(f'{metric.upper()} by Category')
            ax.set_xlabel('Category')
            ax.set_ylabel(metric.upper())
            # Remove the automatic title
            ax.get_figure().suptitle('')
    
    plt.suptitle('Metrics by Category', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_by_category.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Heatmap of average metrics
    pivot_data = df.groupby('category')[metrics_to_plot].mean()
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot_data.T, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': 'Score'})
    plt.title('Average Metrics by Category')
    plt.xlabel('Category')
    plt.ylabel('Metric')
    plt.tight_layout()
    plt.savefig(output_dir / "metrics_heatmap.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Generate text report
    report_text = "Anomaly Detection Evaluation Report\n"
    report_text += "=" * 50 + "\n\n"
    
    # Overall statistics
    report_text += "Overall Statistics:\n"
    report_text += f"Total categories: {len(all_summaries)}\n"
    report_text += f"Total samples: {len(df)}\n\n"
    
    # Average metrics
    report_text += "Average Metrics Across All Categories:\n"
    for metric in metrics_to_plot:
        if metric in df.columns:
            avg_value = df[metric].mean()
            std_value = df[metric].std()
            report_text += f"  {metric.upper()}: {avg_value:.3f} ± {std_value:.3f}\n"
    
    # Save report
    with open(output_dir / "evaluation_report.txt", "w") as f:
        f.write(report_text)
    
    print(f"Report saved to {output_dir}")