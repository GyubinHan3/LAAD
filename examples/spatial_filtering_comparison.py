#!/usr/bin/env python3
"""Compare different spatial clustering metrics for attention filtering."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

# scipy_entropy is used in spatial_entropy_oneill calculation
from scipy.stats import entropy as scipy_entropy
from scipy.spatial.distance import pdist, squareform
from scipy.ndimage import convolve
from sklearn.neighbors import kneighbors_graph
import warnings
from tqdm import tqdm
from PIL import Image
import pickle
import hashlib
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmad.attention import Qwen25VLAnomalyDetectionPipeline
from vlmad.utils.spatial_entropy_utils import (
    leibovici_entropy,
    altieri_entropy,
    batty_entropy,
)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


def create_edge_mask(shape, edge_width=1):
    """Create a mask that excludes edge patches.

    Args:
        shape: Tuple of (height, width) for the attention map
        edge_width: Number of patches to exclude from each edge (default: 1)

    Returns:
        Boolean mask where True means the patch should be included (not an edge)
    """
    h, w = shape
    mask = np.ones((h, w), dtype=bool)

    if edge_width > 0:
        # Set edges to False
        mask[:edge_width, :] = False  # Top edge
        mask[-edge_width:, :] = False  # Bottom edge
        mask[:, :edge_width] = False  # Left edge
        mask[:, -edge_width:] = False  # Right edge

    return mask


def apply_edge_mask(attn_map, edge_mask):
    """Apply edge mask to attention map by setting edge values to 0."""
    if edge_mask is not None:
        masked_map = attn_map.copy()
        masked_map[~edge_mask] = 0
        return masked_map
    return attn_map


class SpatialMetrics:
    """Collection of spatial clustering metrics for 2D attention maps."""

    @staticmethod
    def shannon_entropy(
        attn_map, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """Original Shannon entropy (non-spatial)."""
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        # Flatten the 2D map to 1D for entropy calculation
        attn_flat = attn_map.flatten()
        attn_norm = attn_flat / (attn_flat.sum() + 1e-10)
        # Calculate entropy manually to match the original implementation
        return float(-np.sum(attn_norm * np.log(attn_norm + 1e-10)))

    @staticmethod
    def morans_i(
        attn_map,
        threshold=None,
        binarize=False,
        binarize_threshold=0.01,
        edge_mask=None,
    ):
        """
        Moran's I spatial autocorrelation.
        Positive values indicate clustering, negative indicate dispersion.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        if threshold is not None:
            # Binary version for high values only
            binary_map = (attn_map > threshold).astype(float)
            data = binary_map.flatten()
        else:
            data = attn_map.flatten()

        n = len(data)
        if n == 0:
            return 0.0

        # Create spatial weights matrix (queen contiguity)
        h, w = attn_map.shape
        coords = np.array([(i, j) for i in range(h) for j in range(w)])

        # Build adjacency matrix
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Check if adjacent (8-connectivity)
                    dist = np.abs(coords[i] - coords[j])
                    if dist[0] <= 1 and dist[1] <= 1:
                        # Only connect if both points are not masked
                        if edge_mask is None or (
                            edge_mask.flatten()[i] and edge_mask.flatten()[j]
                        ):
                            W[i, j] = 1

        # Calculate Moran's I
        W_sum = W.sum()
        if W_sum == 0:
            return 0.0

        data_mean = data.mean()
        data_dev = data - data_mean

        numerator = n * np.sum(W * np.outer(data_dev, data_dev))
        denominator = W_sum * np.sum(data_dev**2)

        if denominator == 0:
            return 0.0

        morans_i = numerator / denominator
        return float(morans_i)

    @staticmethod
    def connected_components_stats(
        attn_map, threshold=0.8, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """
        Analyze connected components (blobs) of high attention areas.
        Returns dict with number of components, mean size, max size, and coverage ratio.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        # Create binary mask
        mask = attn_map > threshold

        # Label connected components
        labels, n_components = ndi.label(mask, structure=np.ones((3, 3)))

        if n_components == 0:
            return {
                "n_components": 0,
                "mean_size": 0,
                "max_size": 0,
                "coverage_ratio": 0,
                "largest_component_ratio": 0,
            }

        # Calculate component sizes
        component_sizes = np.bincount(labels.ravel())[1:]  # Exclude background (0)

        # Calculate metrics
        total_pixels = attn_map.size
        high_value_pixels = mask.sum()

        return {
            "n_components": int(n_components),
            "mean_size": float(component_sizes.mean()),
            "max_size": int(component_sizes.max()),
            "coverage_ratio": float(high_value_pixels / total_pixels),
            "largest_component_ratio": float(component_sizes.max() / high_value_pixels)
            if high_value_pixels > 0
            else 0,
        }

    @staticmethod
    def getis_ord_g(
        attn_map, d=2, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """
        Getis-Ord G statistic for hot spot detection.
        Measures concentration of high values.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        h, w = attn_map.shape
        flat_map = attn_map.flatten()
        n = len(flat_map)

        # Create weight matrix based on distance
        coords = np.array([(i, j) for i in range(h) for j in range(w)])
        distances = squareform(pdist(coords))
        W = (distances <= d).astype(float)
        np.fill_diagonal(W, 0)

        # Calculate G statistic
        x_sum = flat_map.sum()
        w_sum = W.sum(axis=1)

        g_values = []
        for i in range(n):
            if w_sum[i] > 0:
                numerator = np.sum(W[i] * flat_map) - (w_sum[i] * x_sum / n)
                s = np.sqrt(np.sum((flat_map - flat_map.mean()) ** 2) / n)
                denominator = s * np.sqrt((n * w_sum[i] - w_sum[i] ** 2) / (n - 1))

                if denominator > 0:
                    g_values.append(numerator / denominator)

        return float(np.mean(g_values)) if g_values else 0.0

    @staticmethod
    def spatial_entropy_oneill(
        attn_map, threshold=0.5, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """
        O'Neill's spatial entropy based on adjacency pairs.
        Lower values indicate more clustering.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        # Create binary map
        binary = (attn_map > threshold).astype(int)

        # Count adjacency patterns (HH, HL, LH, LL)
        h_shifts = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 4-connectivity

        pair_counts = {"HH": 0, "HL": 0, "LH": 0, "LL": 0}
        h, w = binary.shape

        for i in range(h):
            for j in range(w):
                # Skip if masked
                if edge_mask is not None and not edge_mask[i, j]:
                    continue

                current = "H" if binary[i, j] == 1 else "L"

                for di, dj in h_shifts:
                    ni, nj = i + di, j + dj
                    if 0 <= ni < h and 0 <= nj < w:
                        # Skip if neighbor is masked
                        if edge_mask is not None and not edge_mask[ni, nj]:
                            continue

                        neighbor = "H" if binary[ni, nj] == 1 else "L"
                        pair_counts[current + neighbor] += 1

        # Calculate entropy from pair frequencies
        total_pairs = sum(pair_counts.values())
        if total_pairs == 0:
            return 0.0

        probs = [count / total_pairs for count in pair_counts.values() if count > 0]
        return float(scipy_entropy(probs))

    @staticmethod
    def autocorrelation_decay(
        attn_map, max_lag=5, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """
        2D autocorrelation function - measures how quickly correlation decays with distance.
        Faster decay = more localized patterns.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        # Normalize
        attn_norm = attn_map - attn_map.mean()

        autocorr_values = []

        for lag in range(1, max_lag + 1):
            # Calculate autocorrelation at this lag in all directions
            corr_sum = 0
            count = 0

            # Horizontal shifts
            if lag < attn_map.shape[1]:
                corr_sum += np.sum(attn_norm[:, :-lag] * attn_norm[:, lag:])
                count += attn_norm[:, :-lag].size

            # Vertical shifts
            if lag < attn_map.shape[0]:
                corr_sum += np.sum(attn_norm[:-lag, :] * attn_norm[lag:, :])
                count += attn_norm[:-lag, :].size

            if count > 0:
                autocorr_values.append(corr_sum / count)

        # Return the mean decay rate (negative means faster decay = more clustered)
        if len(autocorr_values) > 1:
            decay_rate = np.mean(np.diff(autocorr_values))
            return float(-decay_rate)  # Negative so higher means more clustered
        else:
            return 0.0

    @staticmethod
    def leibovici_entropy(
        attn_map,
        d=2.0,
        threshold=0.01,
        binarize=False,
        binarize_threshold=0.01,
        edge_mask=None,
    ):
        """
        Leibovici's spatial entropy based on co-occurrences within distance d.
        Lower values indicate more spatial clustering.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        result = leibovici_entropy(attn_map, d=d, threshold=threshold)
        return result.entropy

    @staticmethod
    def altieri_entropy(
        attn_map, cut=3, binarize=False, binarize_threshold=0.01, edge_mask=None
    ):
        """
        Altieri's spatial entropy using distance intervals.
        Returns total entropy (mutual info + residue).
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        result = altieri_entropy(attn_map, cut=cut)
        return result.entropy

    @staticmethod
    def batty_entropy(
        attn_map,
        threshold=0.01,
        binarize=False,
        binarize_threshold=0.01,
        edge_mask=None,
    ):
        """
        Batty's spatial entropy based on adjacent pair similarity.
        Lower values indicate more homogeneous regions.
        """
        if binarize:
            attn_map = (attn_map > binarize_threshold).astype(float)

        # Apply edge mask
        if edge_mask is not None:
            attn_map = attn_map.copy()
            attn_map[~edge_mask] = 0

        return batty_entropy(attn_map, threshold=threshold)


def get_cache_path(image_path, prompt, keyword=None):
    """Generate cache file path based on inputs."""
    # Create a unique hash from inputs
    cache_key = f"{image_path}_{prompt}_{keyword}".encode()
    cache_hash = hashlib.md5(cache_key).hexdigest()[:16]

    # Create cache directory
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache")
    os.makedirs(cache_dir, exist_ok=True)

    # Generate cache filename
    img_basename = os.path.basename(image_path).split(".")[0]
    cache_filename = f"spatial_metrics_{img_basename}_{cache_hash}.pkl"

    return os.path.join(cache_dir, cache_filename)


def save_cache(cache_path, results, all_metrics, keyword):
    """Save computation results to cache."""
    cache_data = {
        "results": {
            "generated_text": results["generated_text"],
            "defect_token_positions": results.get("defect_token_positions", {}),
            "attention_analyses": results.get("attention_analyses", {}),
            "image_info": results.get("image_info", {}),
            "attentions": results.get("attentions", []),  # Save raw attention tensors
        },
        "all_metrics": all_metrics,
        "keyword": keyword,
        "version": "1.0",  # Version for future compatibility
    }

    # Save metadata separately as JSON for quick inspection
    metadata_path = cache_path.replace(".pkl", "_metadata.json")
    metadata = {
        "generated_text": results["generated_text"],
        "defect_tokens": list(results.get("defect_token_positions", {}).keys()),
        "keyword_analyzed": keyword,
        "num_metrics": len(all_metrics),
        "cache_version": "1.0",
    }

    print(f"\nSaving cache to: {cache_path}")
    with open(cache_path, "wb") as f:
        pickle.dump(cache_data, f)

    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"Cache saved successfully ({os.path.getsize(cache_path) / 1024 / 1024:.1f} MB)"
    )


def load_cache(cache_path):
    """Load computation results from cache."""
    if not os.path.exists(cache_path):
        return None

    print(f"\nLoading cache from: {cache_path}")
    try:
        with open(cache_path, "rb") as f:
            cache_data = pickle.load(f)

        # Check version compatibility
        if cache_data.get("version", "0.0") != "1.0":
            print("Warning: Cache version mismatch, ignoring cache")
            return None

        print(f"Cache loaded successfully")
        return cache_data
    except Exception as e:
        print(f"Error loading cache: {e}")
        return None


def analyze_spatial_metrics(
    pipeline,
    image_path,
    prompt,
    keyword_to_analyze=None,
    save_all_attention_maps=False,
    use_cache=False,
    save_cache_flag=False,
    binarize=False,
    binarize_threshold=0.01,
    output_dir=".",
    edge_ignore=0,
):
    """Analyze attention using multiple spatial metrics.

    Args:
        edge_ignore: Number of patches to ignore from each edge (0=no edge masking)
    """

    # Check cache first if requested
    cache_path = get_cache_path(image_path, prompt, keyword_to_analyze)

    if use_cache:
        cache_data = load_cache(cache_path)
        if cache_data is not None:
            # Extract data from cache
            results = cache_data["results"]
            all_metrics = cache_data["all_metrics"]
            keyword_to_analyze = cache_data["keyword"]

            print(f"\nUsing cached results for keyword: '{keyword_to_analyze}'")
            print(f"Generated text: {results['generated_text']}")
            print(
                f"Defect tokens found: {list(results.get('defect_token_positions', {}).keys())}"
            )

            # Skip to visualization
            create_metric_comparison_plots(
                all_metrics,
                keyword_to_analyze,
                binarize=binarize,
                binarize_threshold=binarize_threshold,
                output_dir=output_dir,
                sum_threshold=pipeline.extractor.sum_threshold,
            )
            print_metric_statistics(
                all_metrics,
                pipeline.extractor.sum_threshold,
                pipeline.extractor.entropy_threshold,
            )
            print_best_heads_by_metric(
                all_metrics, sum_threshold=pipeline.extractor.sum_threshold
            )

            # Note: Cached metrics may not reflect current edge_ignore setting
            if edge_ignore > 0:
                print(
                    f"\nWARNING: Using cached metrics. Edge masking setting ({edge_ignore}) may differ from cached data."
                )

            if save_all_attention_maps:
                print(f"\n--- SAVING ALL ATTENTION MAPS WITH SPATIAL METRICS ---")
                save_all_attention_maps_with_metrics(
                    results,
                    all_metrics,
                    results["attention_analyses"][keyword_to_analyze][0][
                        "token_position"
                    ],
                    keyword_to_analyze,
                    results["image_info"]["token_grid"],
                    image_path,
                    output_dir,
                )

            return all_metrics

    # If not using cache or cache miss, compute normally
    print(f"Processing: {image_path}")
    results = pipeline.process_image(
        image_path=image_path, prompt=prompt, max_new_tokens=50, analyze_attention=True
    )

    print(f"\nGenerated text: {results['generated_text']}")
    print(
        f"Defect tokens found: {list(results.get('defect_token_positions', {}).keys())}"
    )

    if "attention_analyses" not in results:
        print("No attention analysis found.")
        return

    # Select keyword
    if keyword_to_analyze is None:
        defect_keywords = list(results["defect_token_positions"].keys())
        if defect_keywords:
            keyword_to_analyze = defect_keywords[0]
        else:
            print("No defect keywords found.")
            return

    print(f"\n{'=' * 80}")
    print(f"SPATIAL METRICS COMPARISON FOR KEYWORD: '{keyword_to_analyze}'")
    print(f"{'=' * 80}")

    analyses = results["attention_analyses"].get(keyword_to_analyze, [])
    if not analyses:
        print(f"No analysis found for keyword '{keyword_to_analyze}'")
        return

    # Get token info
    analysis = analyses[0]
    token_idx = analysis["token_position"]
    token_text = analysis["token_text"]

    print(f"\nToken: '{token_text}' at position {token_idx}")

    # Prepare to collect metrics for all heads
    all_metrics = []
    image_start, image_end = results["image_info"]["image_token_range"]
    grid_shape = results["image_info"]["token_grid"]

    # Process each attention head
    for layer_idx in tqdm(range(36), desc="Layers"):
        for head_idx in tqdm(range(16), desc=f"Heads (layer {layer_idx})", leave=False):
            if token_idx < len(results["attentions"]):
                layer_attn = results["attentions"][token_idx][layer_idx]
                attn_to_image = (
                    layer_attn[0, head_idx, -1, image_start:image_end].cpu().numpy()
                )

                # Reshape to 2D grid
                if len(attn_to_image) == grid_shape[0] * grid_shape[1]:
                    attn_2d = attn_to_image.reshape(grid_shape)

                    # Create edge mask if needed
                    edge_mask = (
                        create_edge_mask(grid_shape, edge_ignore)
                        if edge_ignore > 0
                        else None
                    )

                    # Calculate all metrics
                    metrics = {
                        "layer": layer_idx,
                        "head": head_idx,
                        "sum": float(attn_to_image.sum()),
                        # Original metric
                        "shannon_entropy": SpatialMetrics.shannon_entropy(
                            attn_2d,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        # Spatial clustering metrics
                        "morans_i": SpatialMetrics.morans_i(
                            attn_2d,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        "morans_i_binary": SpatialMetrics.morans_i(
                            attn_2d,
                            threshold=0.01,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        # Connected components
                        **{
                            f"cc_{k}": v
                            for k, v in SpatialMetrics.connected_components_stats(
                                attn_2d,
                                threshold=0.01,
                                binarize=binarize,
                                binarize_threshold=binarize_threshold,
                                edge_mask=edge_mask,
                            ).items()
                        },
                        # Hot spot detection
                        "getis_ord_g": SpatialMetrics.getis_ord_g(
                            attn_2d,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        # Spatial entropy metrics
                        "spatial_entropy": SpatialMetrics.spatial_entropy_oneill(
                            attn_2d,
                            threshold=0.01,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        "leibovici_entropy": SpatialMetrics.leibovici_entropy(
                            attn_2d,
                            d=2.0,
                            threshold=0.01,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        "altieri_entropy": SpatialMetrics.altieri_entropy(
                            attn_2d,
                            cut=3,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        "batty_entropy": SpatialMetrics.batty_entropy(
                            attn_2d,
                            threshold=0.01,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        # Autocorrelation
                        "autocorr_decay": SpatialMetrics.autocorrelation_decay(
                            attn_2d,
                            binarize=binarize,
                            binarize_threshold=binarize_threshold,
                            edge_mask=edge_mask,
                        ),
                        # Keep attention map for visualization
                        "attention_map": attn_2d,
                    }

                    all_metrics.append(metrics)

    # Save cache if requested
    if save_cache_flag:
        save_cache(cache_path, results, all_metrics, keyword_to_analyze)

    # Create comparison visualizations
    create_metric_comparison_plots(
        all_metrics,
        keyword_to_analyze,
        binarize=binarize,
        binarize_threshold=binarize_threshold,
        output_dir=output_dir,
        sum_threshold=pipeline.extractor.sum_threshold,
    )

    # Print statistical summary
    print_metric_statistics(
        all_metrics,
        pipeline.extractor.sum_threshold,
        pipeline.extractor.entropy_threshold,
    )

    # Find best heads according to each metric
    print_best_heads_by_metric(
        all_metrics, sum_threshold=pipeline.extractor.sum_threshold
    )

    # Save individual attention maps if requested
    if save_all_attention_maps:
        print(f"\n--- SAVING ALL ATTENTION MAPS WITH SPATIAL METRICS ---")
        save_all_attention_maps_with_metrics(
            results,
            all_metrics,
            token_idx,
            keyword_to_analyze,
            grid_shape,
            image_path,
            output_dir,
        )

    return all_metrics


def create_metric_comparison_plots(
    all_metrics,
    keyword,
    binarize=False,
    binarize_threshold=0.01,
    output_dir=".",
    sum_threshold=0.1,
):
    """Create comprehensive comparison plots for all metrics."""

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Define metrics to compare
    metric_names = [
        ("shannon_entropy", "Shannon Entropy", "lower_better"),
        ("morans_i_binary", "Moran's I (Binary)", "higher_better"),
        ("cc_largest_component_ratio", "Largest Component Ratio", "higher_better"),
        ("getis_ord_g", "Getis-Ord G", "higher_better"),
        ("spatial_entropy", "O'Neill Spatial Entropy", "lower_better"),
        ("leibovici_entropy", "Leibovici Entropy", "lower_better"),
        ("altieri_entropy", "Altieri Entropy", "lower_better"),
        ("batty_entropy", "Batty Entropy", "lower_better"),
        ("autocorr_decay", "Autocorrelation Clustering", "higher_better"),
    ]

    # Create a single figure with all metrics
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    axes = axes.flatten()

    for idx, (metric_key, metric_label, direction) in enumerate(metric_names):
        if idx < len(axes):
            ax = axes[idx]
        else:
            continue

        # Extract metric values and attention sums
        sums = [m["sum"] for m in all_metrics]
        metric_values = [m[metric_key] for m in all_metrics]

        # Color based on original filtering
        colors = []
        for m in all_metrics:
            if m["sum"] >= 0.1 and m["shannon_entropy"] <= 5.0:
                colors.append("green")
            else:
                colors.append("red")

        # Scatter plot
        scatter = ax.scatter(sums, metric_values, c=colors, alpha=0.6, s=20)

        # Add threshold lines
        ax.axvline(0.1, color="blue", linestyle="--", alpha=0.5, label="Sum threshold")

        # Add metric-specific threshold suggestions
        positive_values = [v for v in metric_values if v > 0]
        if positive_values:  # Only calculate percentile if we have positive values
            if direction == "lower_better":
                threshold = np.percentile(positive_values, 33)
                ax.axhline(
                    threshold,
                    color="orange",
                    linestyle="--",
                    alpha=0.5,
                    label=f"Suggested threshold: {threshold:.2f}",
                )
            else:
                threshold = np.percentile(positive_values, 67)
                ax.axhline(
                    threshold,
                    color="orange",
                    linestyle="--",
                    alpha=0.5,
                    label=f"Suggested threshold: {threshold:.2f}",
                )

        ax.set_xlabel("Attention Sum")
        ax.set_ylabel(metric_label)
        ax.set_title(f"{metric_label} vs Attention Sum")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # Save the figure
    title_suffix = f" (Binarized, threshold={binarize_threshold})" if binarize else ""
    fig.suptitle(
        f'Spatial Metrics Comparison for "{keyword}"{title_suffix}', fontsize=16
    )
    fig.tight_layout()

    file_path = os.path.join(output_dir, f"spatial_metrics_comparison_{keyword}.png")

    fig.savefig(file_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved comparison plot to:")
    print(f"  - {file_path}")

    # Create correlation matrix
    create_metric_correlation_plot(all_metrics, keyword, output_dir)

    # Create top heads visualization for each metric
    create_top_heads_by_metric(
        all_metrics, keyword, output_dir, sum_threshold=sum_threshold
    )


def create_metric_correlation_plot(all_metrics, keyword, output_dir="."):
    """Create correlation matrix between different metrics."""

    metrics_to_correlate = [
        "sum",
        "shannon_entropy",
        "morans_i_binary",
        "cc_largest_component_ratio",
        "getis_ord_g",
        "spatial_entropy",
        "leibovici_entropy",
        "altieri_entropy",
        "batty_entropy",
        "autocorr_decay",
    ]

    # Extract values
    data = []
    for metric in metrics_to_correlate:
        values = [m[metric] for m in all_metrics]
        data.append(values)

    data = np.array(data)

    # Calculate correlation matrix
    corr_matrix = np.corrcoef(data)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Correlation Coefficient")

    # Set ticks
    ax.set_xticks(np.arange(len(metrics_to_correlate)))
    ax.set_yticks(np.arange(len(metrics_to_correlate)))
    ax.set_xticklabels(metrics_to_correlate, rotation=45, ha="right")
    ax.set_yticklabels(metrics_to_correlate)

    # Add correlation values
    for i in range(len(metrics_to_correlate)):
        for j in range(len(metrics_to_correlate)):
            text = ax.text(
                j,
                i,
                f"{corr_matrix[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if abs(corr_matrix[i, j]) > 0.5 else "black",
            )

    ax.set_title(f'Metric Correlation Matrix for "{keyword}"')
    plt.tight_layout()

    corr_file = os.path.join(output_dir, f"metric_correlation_{keyword}.png")
    plt.savefig(corr_file, dpi=150, bbox_inches="tight")
    print(f"  - {corr_file}")
    plt.close()


def create_top_heads_by_metric(
    all_metrics, keyword, output_dir=".", top_n=10, sum_threshold=0.1
):
    """Visualize top attention heads according to each metric."""

    from PIL import Image

    # Define which metrics to show - include all SpatialMetrics methods
    metrics_to_show = [
        ("shannon_entropy", "Lowest Shannon Entropy", lambda x: -x),  # Lower is better
        ("morans_i", "Highest Moran's I", lambda x: x),  # Higher is better
        (
            "morans_i_binary",
            "Highest Moran's I (Binary)",
            lambda x: x,
        ),  # Higher is better
        (
            "cc_largest_component_ratio",
            "Largest Component Ratio",
            lambda x: x,
        ),  # Higher is better
        (
            "cc_n_components",
            "Fewest Components",
            lambda x: -x,
        ),  # Lower is better (more focused)
        ("getis_ord_g", "Highest Getis-Ord G", lambda x: x),  # Higher is better
        ("spatial_entropy", "Lowest O'Neill Entropy", lambda x: -x),  # Lower is better
        (
            "leibovici_entropy",
            "Lowest Leibovici Entropy",
            lambda x: -x,
        ),  # Lower is better
        ("altieri_entropy", "Lowest Altieri Entropy", lambda x: -x),  # Lower is better
        ("batty_entropy", "Lowest Batty Entropy", lambda x: -x),  # Lower is better
        (
            "autocorr_decay",
            "Highest Autocorr Clustering",
            lambda x: x,
        ),  # Higher is better
    ]

    fig, axes = plt.subplots(
        len(metrics_to_show),
        top_n + 1,
        figsize=(3 * (top_n + 1), 3 * len(metrics_to_show)),
    )

    for metric_idx, (metric_key, metric_label, sort_key) in enumerate(metrics_to_show):
        # Filter heads with sufficient attention sum
        valid_heads = [m for m in all_metrics if m["sum"] >= sum_threshold]

        # Sort by metric
        sorted_heads = sorted(valid_heads, key=lambda x: sort_key(x[metric_key]))[
            :top_n
        ]

        # Label for this row
        axes[metric_idx, 0].text(
            0.5,
            0.5,
            metric_label,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            transform=axes[metric_idx, 0].transAxes,
        )
        axes[metric_idx, 0].axis("off")

        # Show top heads
        for head_idx, head_data in enumerate(sorted_heads):
            ax = axes[metric_idx, head_idx + 1]

            # Show attention map
            attn_map = head_data["attention_map"]
            im = ax.imshow(attn_map, cmap="hot", interpolation="nearest")

            # Add title with metrics
            title = f"L{head_data['layer']} H{head_data['head']}\n"
            title += f"{metric_key}: {head_data[metric_key]:.3f}\n"
            title += f"sum: {head_data['sum']:.3f}"

            ax.set_title(title, fontsize=8)
            ax.axis("off")

    plt.suptitle(f'Top Attention Heads by Different Metrics - "{keyword}"', fontsize=14)
    plt.tight_layout()

    heads_file = os.path.join(output_dir, f"top_heads_by_metric_{keyword}.png")
    plt.savefig(heads_file, dpi=150, bbox_inches="tight")
    print(f"  - {heads_file}")
    plt.close()


def print_metric_statistics(all_metrics, sum_threshold, entropy_threshold):
    """Print detailed statistics for each metric."""

    print("\n" + "=" * 80)
    print("METRIC STATISTICS")
    print("=" * 80)

    # Original filtering results
    original_passed = [
        m
        for m in all_metrics
        if m["sum"] >= sum_threshold and m["shannon_entropy"] <= entropy_threshold
    ]

    print(f"\nOriginal filtering (sum≥{sum_threshold}, entropy≤{entropy_threshold}):")
    print(
        f"  Passed: {len(original_passed)}/{len(all_metrics)} ({100 * len(original_passed) / len(all_metrics):.1f}%)"
    )

    # Compare with spatial metrics
    print("\n" + "-" * 60)
    print("SPATIAL METRIC FILTERING COMPARISON")
    print("-" * 60)

    # Test different metrics
    test_configs = [
        ("morans_i_binary", 0.3, "higher"),
        ("cc_largest_component_ratio", 0.3, "higher"),
        ("getis_ord_g", 2.0, "higher"),
        ("spatial_entropy", 1.5, "lower"),
        ("leibovici_entropy", 1.0, "lower"),
        ("altieri_entropy", 2.0, "lower"),
        ("batty_entropy", 0.7, "lower"),
        ("autocorr_decay", 0.001, "higher"),
    ]

    for metric_name, threshold, direction in test_configs:
        if direction == "higher":
            spatial_passed = [
                m
                for m in all_metrics
                if m["sum"] >= sum_threshold and m[metric_name] >= threshold
            ]
        else:
            spatial_passed = [
                m
                for m in all_metrics
                if m["sum"] >= sum_threshold and m[metric_name] <= threshold
            ]

        # Calculate overlap with original
        overlap = [m for m in spatial_passed if m in original_passed]

        print(f"\n{metric_name} (threshold {direction} {threshold}):")
        print(
            f"  Passed: {len(spatial_passed)}/{len(all_metrics)} ({100 * len(spatial_passed) / len(all_metrics):.1f}%)"
        )
        print(
            f"  Overlap with original: {len(overlap)}/{len(original_passed)} ({100 * len(overlap) / len(original_passed) if original_passed else 0:.1f}%)"
        )

        # Show distribution stats
        values = [m[metric_name] for m in all_metrics if m["sum"] >= sum_threshold]
        if values:
            print(
                f"  Distribution: min={min(values):.3f}, median={np.median(values):.3f}, max={max(values):.3f}"
            )


def print_best_heads_by_metric(all_metrics, sum_threshold=0.1):
    """Print the best performing heads according to each metric."""

    print("\n" + "=" * 80)
    print("TOP PERFORMING HEADS BY EACH METRIC")
    print("=" * 80)

    # Filter heads with reasonable attention sum
    valid_heads = [m for m in all_metrics if m["sum"] >= sum_threshold]

    # Define metrics and their optimization direction - all from SpatialMetrics
    metrics_info = [
        ("shannon_entropy", "Lowest Shannon Entropy", False),
        ("morans_i", "Highest Moran's I", True),
        ("morans_i_binary", "Highest Moran's I (Binary)", True),
        ("cc_largest_component_ratio", "Largest Connected Component", True),
        ("cc_n_components", "Fewest Components", False),
        ("cc_mean_size", "Largest Mean Component Size", True),
        ("cc_max_size", "Largest Max Component Size", True),
        ("cc_coverage_ratio", "Highest Coverage Ratio", True),
        ("getis_ord_g", "Highest Getis-Ord G", True),
        ("spatial_entropy", "Lowest O'Neill Spatial Entropy", False),
        ("leibovici_entropy", "Lowest Leibovici Entropy", False),
        ("altieri_entropy", "Lowest Altieri Entropy", False),
        ("batty_entropy", "Lowest Batty Entropy", False),
        ("autocorr_decay", "Highest Autocorrelation Clustering", True),
    ]

    for metric_key, metric_label, higher_better in metrics_info:
        print(f"\n{metric_label}:")

        # Sort appropriately
        sorted_heads = sorted(
            valid_heads, key=lambda x: x[metric_key], reverse=higher_better
        )[:10]

        for i, head in enumerate(sorted_heads):
            print(
                f"  {i + 1:2d}. Layer {head['layer']:2d}, Head {head['head']:2d}: "
                f"{metric_key}={head[metric_key]:.4f}, sum={head['sum']:.4f}"
            )


def save_all_attention_maps_with_metrics(
    results, all_metrics, token_idx, keyword, grid_shape, image_path, output_dir="."
):
    """Save attention maps for all layers/heads with spatial metrics annotations."""
    import os
    from PIL import Image

    # Create output directory
    attention_dir = os.path.join(
        output_dir, f"spatial_attention_maps_{keyword}_token{token_idx}"
    )
    os.makedirs(attention_dir, exist_ok=True)

    # Load original image
    original_img = Image.open(image_path).convert("RGB")

    print(f"Saving attention maps to: {attention_dir}/")

    # Process each layer
    metrics_by_layer_head = {(m["layer"], m["head"]): m for m in all_metrics}

    for layer_idx in range(36):
        print(f"  Processing layer {layer_idx}...", end="", flush=True)

        # Create figure for this layer
        fig, axes = plt.subplots(4, 4, figsize=(20, 20))
        axes = axes.flatten()

        fig.suptitle(
            f'Layer {layer_idx} - All Heads with Spatial Metrics\nToken: "{keyword}" at position {token_idx}',
            fontsize=16,
        )

        # Process each head
        for head_idx in range(16):
            ax = axes[head_idx]

            # Get metrics for this head
            metrics = metrics_by_layer_head.get((layer_idx, head_idx))

            if metrics:
                attn_map = metrics["attention_map"]

                # Create overlay
                attn_resized = np.repeat(np.repeat(attn_map, 10, axis=0), 10, axis=1)
                img_resized = original_img.resize(
                    (attn_resized.shape[1], attn_resized.shape[0]),
                    Image.Resampling.LANCZOS,
                )
                img_array = np.array(img_resized)

                # Normalize and create overlay
                attn_norm = (attn_map - attn_map.min()) / (
                    attn_map.max() - attn_map.min() + 1e-10
                )
                attn_resized_norm = np.repeat(
                    np.repeat(attn_norm, 10, axis=0), 10, axis=1
                )
                attn_colored = plt.cm.hot(attn_resized_norm)[:, :, :3] * 255

                # Blend
                alpha = 0.6
                blended = (1 - alpha) * img_array + alpha * attn_colored
                blended = blended.astype(np.uint8)

                ax.imshow(blended)

                # Add metrics info - check which metrics pass their thresholds
                passed_original = (
                    metrics["sum"] >= 0.1 and metrics["shannon_entropy"] <= 5.0
                )
                passed_morans = (
                    metrics["sum"] >= 0.1 and metrics["morans_i_binary"] >= 0.3
                )
                passed_cc = (
                    metrics["sum"] >= 0.1
                    and metrics["cc_largest_component_ratio"] >= 0.3
                )
                passed_getis = metrics["sum"] >= 0.1 and metrics["getis_ord_g"] >= 2.0
                passed_oneill = (
                    metrics["sum"] >= 0.1 and metrics["spatial_entropy"] <= 1.5
                )
                passed_leibovici = (
                    metrics["sum"] >= 0.1 and metrics["leibovici_entropy"] <= 1.0
                )
                passed_altieri = (
                    metrics["sum"] >= 0.1 and metrics["altieri_entropy"] <= 2.0
                )
                passed_batty = metrics["sum"] >= 0.1 and metrics["batty_entropy"] <= 0.7

                # Count how many metrics pass
                passes = sum(
                    [
                        passed_original,
                        passed_morans,
                        passed_cc,
                        passed_getis,
                        passed_oneill,
                        passed_leibovici,
                        passed_altieri,
                        passed_batty,
                    ]
                )

                # Color code based on how many criteria pass
                if passes >= 6:
                    title_color = "darkgreen"
                elif passes >= 3:
                    title_color = "orange"
                else:
                    title_color = "red"

                # Create detailed title with all metrics
                title = f"Head {head_idx}\n"
                title += f"Sum={metrics['sum']:.3f}, Shannon={metrics['shannon_entropy']:.2f}\n"
                title += f"Moran's I={metrics['morans_i_binary']:.3f}, CC={metrics['cc_largest_component_ratio']:.2f}\n"
                title += f"G-Ord={metrics['getis_ord_g']:.2f}, O'Neill={metrics['spatial_entropy']:.2f}\n"
                title += f"Leib={metrics['leibovici_entropy']:.2f}, Alt={metrics['altieri_entropy']:.2f}\n"
                title += f"Batty={metrics['batty_entropy']:.2f}, Auto={metrics['autocorr_decay']:.3f}"

                ax.set_title(title, fontsize=7, color=title_color, weight="bold")
                ax.axis("off")

                # Add small indicators for pass/fail (using abbreviations)
                indicator_y = 0.02
                indicator_x = 0.05
                indicator_spacing = 0.11

                indicators = [
                    (passed_original, "S"),  # Shannon
                    (passed_morans, "M"),  # Moran's I
                    (passed_cc, "C"),  # Connected Components
                    (passed_getis, "G"),  # Getis-Ord
                    (passed_oneill, "O"),  # O'Neill
                    (passed_leibovici, "L"),  # Leibovici
                    (passed_altieri, "A"),  # Altieri
                    (passed_batty, "B"),  # Batty
                ]

                for i, (passed, letter) in enumerate(indicators):
                    if passed:
                        ax.text(
                            indicator_x + i * indicator_spacing,
                            indicator_y,
                            letter,
                            transform=ax.transAxes,
                            color="green",
                            fontsize=10,
                            weight="bold",
                        )
                    else:
                        ax.text(
                            indicator_x + i * indicator_spacing,
                            indicator_y,
                            letter,
                            transform=ax.transAxes,
                            color="red",
                            fontsize=10,
                            alpha=0.3,
                        )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No Data",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=12,
                )
                ax.axis("off")

        plt.tight_layout()
        plt.savefig(
            os.path.join(attention_dir, f"layer_{layer_idx:02d}_spatial_metrics.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print(" Done!")

    # Create summary comparison
    print("  Creating spatial metrics summary...", end="", flush=True)
    create_spatial_metrics_summary(all_metrics, keyword, attention_dir, original_img)
    print(" Done!")

    print(f"\nAll attention maps saved to: {attention_dir}/")
    print(f"  - Individual layers: layer_XX_spatial_metrics.png")
    print(f"  - Metrics summary: spatial_metrics_summary.png")
    print("\nIndicator Legend:")
    print("  S = Shannon Entropy ≤ 5.0 (Original)")
    print("  M = Moran's I ≥ 0.3")
    print("  C = Connected Components ratio ≥ 0.3")
    print("  G = Getis-Ord G ≥ 2.0")
    print("  O = O'Neill Entropy ≤ 1.5")
    print("  L = Leibovici Entropy ≤ 1.0")
    print("  A = Altieri Entropy ≤ 2.0")
    print("  B = Batty Entropy ≤ 0.7")
    print("\nColor coding:")
    print("  Dark Green = 6+ metrics pass")
    print("  Orange = 3-5 metrics pass")
    print("  Red = <3 metrics pass")


def create_spatial_metrics_summary(all_metrics, keyword, attention_dir, original_img):
    """Create summary showing heads that pass different spatial criteria."""

    # Filter heads by different criteria
    original_passed = [
        m for m in all_metrics if m["sum"] >= 0.1 and m["shannon_entropy"] <= 5.0
    ]
    morans_passed = [
        m for m in all_metrics if m["sum"] >= 0.1 and m["morans_i_binary"] >= 0.3
    ]
    cc_passed = [
        m
        for m in all_metrics
        if m["sum"] >= 0.1 and m["cc_largest_component_ratio"] >= 0.3
    ]

    # Sort by respective metrics
    original_passed.sort(key=lambda x: x["shannon_entropy"])
    morans_passed.sort(key=lambda x: -x["morans_i_binary"])
    cc_passed.sort(key=lambda x: -x["cc_largest_component_ratio"])

    # Create figure
    fig, axes = plt.subplots(3, 7, figsize=(21, 9))

    # Row labels
    row_labels = [
        "Original\n(Shannon Entropy)",
        "Moran's I\n(Binary)",
        "Connected\nComponents",
    ]

    for row_idx, (label, passed_heads) in enumerate(
        zip(row_labels, [original_passed, morans_passed, cc_passed])
    ):
        # Label
        axes[row_idx, 0].text(
            0.5,
            0.5,
            label,
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            transform=axes[row_idx, 0].transAxes,
        )
        axes[row_idx, 0].axis("off")

        # Show top 6 heads
        for col_idx in range(1, 7):
            ax = axes[row_idx, col_idx]

            if col_idx - 1 < len(passed_heads):
                head_data = passed_heads[col_idx - 1]
                attn_map = head_data["attention_map"]

                # Create overlay
                attn_resized = np.repeat(np.repeat(attn_map, 8, axis=0), 8, axis=1)
                img_resized = original_img.resize(
                    (attn_resized.shape[1], attn_resized.shape[0]),
                    Image.Resampling.LANCZOS,
                )
                img_array = np.array(img_resized)

                attn_norm = (attn_map - attn_map.min()) / (
                    attn_map.max() - attn_map.min() + 1e-10
                )
                attn_resized_norm = np.repeat(
                    np.repeat(attn_norm, 8, axis=0), 8, axis=1
                )
                attn_colored = plt.cm.hot(attn_resized_norm)[:, :, :3] * 255

                alpha = 0.5
                blended = (1 - alpha) * img_array + alpha * attn_colored
                blended = blended.astype(np.uint8)

                ax.imshow(blended)
                ax.set_title(f"L{head_data['layer']} H{head_data['head']}", fontsize=9)
                ax.axis("off")
            else:
                ax.axis("off")

    plt.suptitle(f'Top Heads by Different Spatial Criteria - "{keyword}"', fontsize=14)
    plt.tight_layout()
    plt.savefig(
        os.path.join(attention_dir, "spatial_metrics_summary.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare spatial clustering metrics for attention filtering"
    )
    parser.add_argument(
        "--image-path",
        type=str,
        default="/datasets2/mvtec/hazelnut/test/crack/005.png",
        help="Path to image",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Analyze this image for any defects, cracks, or anomalies.",
        help="Prompt for analysis",
    )
    parser.add_argument(
        "--keyword", type=str, default=None, help="Specific keyword to analyze"
    )
    parser.add_argument(
        "--sum-threshold", type=float, default=0.1, help="Attention sum threshold"
    )
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=5.0,
        help="Attention entropy threshold",
    )
    parser.add_argument(
        "--save-all-attention-maps",
        action="store_true",
        help="Save visualization for all layers and heads with spatial metrics (creates many images)",
    )
    parser.add_argument(
        "--save-cache",
        action="store_true",
        help="Save computed attention and metrics to cache for faster future runs",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Use cached attention and metrics if available",
    )
    parser.add_argument(
        "--binarize",
        action="store_true",
        help="Binarize attention maps before calculating metrics",
    )
    parser.add_argument(
        "--binarize-threshold",
        type=float,
        default=0.01,
        help="Threshold for binarizing attention maps (default: 0.01)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Directory to save output files (default: current directory)",
    )
    parser.add_argument(
        "--edge-ignore",
        type=int,
        default=0,
        help="Number of patches to ignore from each edge during metric calculation (default: 0)",
    )

    args = parser.parse_args()

    # Initialize pipeline
    print("Initializing Qwen2.5-VL pipeline...")
    pipeline = Qwen25VLAnomalyDetectionPipeline(
        device="cuda",
        sum_threshold=args.sum_threshold,
        entropy_threshold=args.entropy_threshold,
        mask_threshold=0.5,
    )

    # Create output directory if specified
    if args.output_dir != ".":
        os.makedirs(args.output_dir, exist_ok=True)
        print(f"Output directory: {os.path.abspath(args.output_dir)}")

    # Run analysis
    all_metrics = analyze_spatial_metrics(
        pipeline,
        args.image_path,
        args.prompt,
        keyword_to_analyze=args.keyword,
        save_all_attention_maps=args.save_all_attention_maps,
        use_cache=args.use_cache,
        save_cache_flag=args.save_cache,
        binarize=args.binarize,
        binarize_threshold=args.binarize_threshold,
        output_dir=args.output_dir,
        edge_ignore=args.edge_ignore,
    )

    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE!")
    print("=" * 80)

    if args.binarize:
        print(f"\n** BINARIZATION APPLIED with threshold {args.binarize_threshold} **")

    if args.edge_ignore > 0:
        print(
            f"\n** EDGE MASKING APPLIED: ignoring {args.edge_ignore} patches from each edge **"
        )

    print("\nKey findings:")
    print("- Shannon entropy ignores spatial relationships between attention values")
    print("- Moran's I and connected components better capture spatial clustering")
    print("- Different metrics highlight different types of attention patterns")
    print("- Consider using spatial metrics for more robust attention filtering")

    print("\nGenerated files in:")
    print(f"  Output directory: {os.path.abspath(args.output_dir)}")
    print("\nFiles created:")
    print(
        f"  - {os.path.join(args.output_dir, f'spatial_metrics_comparison_{args.keyword or "[keyword]"}.png')}"
    )
    print(
        f"  - {os.path.join(args.output_dir, f'metric_correlation_{args.keyword or "[keyword]"}.png')}"
    )
    print(
        f"  - {os.path.join(args.output_dir, f'top_heads_by_metric_{args.keyword or "[keyword]"}.png')}"
    )

    if args.save_all_attention_maps:
        print(
            f"  - {os.path.join(args.output_dir, f'spatial_attention_maps_{args.keyword or "[keyword]"}_token[X]/')} (directory with all attention maps)"
        )

    if args.save_cache:
        cache_path = get_cache_path(args.image_path, args.prompt, args.keyword)
        print(f"\nCache saved to: {cache_path}")
        print("Use --use-cache flag to reuse these results in future runs")


if __name__ == "__main__":
    main()
