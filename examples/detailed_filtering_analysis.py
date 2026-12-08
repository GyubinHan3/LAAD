#!/usr/bin/env python3
"""Detailed analysis of attention filtering process."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmad.attention import Qwen25VLAnomalyDetectionPipeline, aggregate_attention_maps


def analyze_filtering_process(
    pipeline, image_path, prompt, keyword_to_analyze=None, save_all_attention_maps=False
):
    """Analyze the attention filtering process in detail."""

    # Process image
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

    # Select keyword to analyze
    if keyword_to_analyze is None:
        # Use first defect keyword found
        defect_keywords = list(results["defect_token_positions"].keys())
        if defect_keywords:
            keyword_to_analyze = defect_keywords[0]
        else:
            print("No defect keywords found.")
            return

    print(f"\n{'=' * 80}")
    print(f"DETAILED FILTERING ANALYSIS FOR KEYWORD: '{keyword_to_analyze}'")
    print(f"{'=' * 80}")

    analyses = results["attention_analyses"].get(keyword_to_analyze, [])
    if not analyses:
        print(f"No analysis found for keyword '{keyword_to_analyze}'")
        return

    # Analyze first occurrence
    analysis = analyses[0]
    token_idx = analysis["token_position"]
    token_text = analysis["token_text"]

    print(f"\nToken: '{token_text}' at position {token_idx}")
    print(f"Sum threshold: {pipeline.extractor.sum_threshold}")
    print(f"Entropy threshold: {pipeline.extractor.entropy_threshold}")

    # Collect all attention data before filtering
    all_heads_data = []
    for layer_idx in range(36):  # All layers
        for head_idx in range(16):  # All heads
            # Get attention from raw data
            if token_idx < len(results["attentions"]):
                layer_attn = results["attentions"][token_idx][layer_idx]
                image_start, image_end = results["image_info"]["image_token_range"]

                # Extract attention to image tokens
                attn_to_image = (
                    layer_attn[0, head_idx, -1, image_start:image_end].cpu().numpy()
                )

                # Calculate metrics
                attn_sum = float(attn_to_image.sum())
                head_attn_norm = attn_to_image / (attn_to_image.sum() + 1e-10)
                attn_entropy = float(
                    -np.sum(head_attn_norm * np.log(head_attn_norm + 1e-10))
                )

                passed = (
                    attn_sum >= pipeline.extractor.sum_threshold
                    and attn_entropy <= pipeline.extractor.entropy_threshold
                )

                all_heads_data.append(
                    {
                        "layer": layer_idx,
                        "head": head_idx,
                        "sum": attn_sum,
                        "entropy": attn_entropy,
                        "passed": passed,
                    }
                )

    # Show statistics
    passed_heads = [h for h in all_heads_data if h["passed"]]
    failed_heads = [h for h in all_heads_data if not h["passed"]]

    print(f"\n--- FILTERING RESULTS ---")
    print(f"Total heads: {len(all_heads_data)}")
    print(
        f"Passed: {len(passed_heads)} ({100 * len(passed_heads) / len(all_heads_data):.1f}%)"
    )
    print(
        f"Failed: {len(failed_heads)} ({100 * len(failed_heads) / len(all_heads_data):.1f}%)"
    )

    # Analyze why heads failed
    failed_low_sum = [
        h for h in failed_heads if h["sum"] < pipeline.extractor.sum_threshold
    ]
    failed_high_entropy = [
        h for h in failed_heads if h["entropy"] > pipeline.extractor.entropy_threshold
    ]
    failed_both = [
        h
        for h in failed_heads
        if h["sum"] < pipeline.extractor.sum_threshold
        and h["entropy"] > pipeline.extractor.entropy_threshold
    ]

    print(f"\n--- FAILURE REASONS ---")
    print(f"Failed due to low sum only: {len(failed_low_sum) - len(failed_both)}")
    print(
        f"Failed due to high entropy only: {len(failed_high_entropy) - len(failed_both)}"
    )
    print(f"Failed due to both: {len(failed_both)}")

    # Show examples of passed heads
    print(f"\n--- TOP 10 PASSED HEADS (sorted by lowest entropy) ---")
    passed_heads_sorted = sorted(passed_heads, key=lambda x: x["entropy"])
    for i, head in enumerate(passed_heads_sorted[:10]):
        print(
            f"  {i + 1}. Layer {head['layer']:2d}, Head {head['head']:2d}: "
            f"sum={head['sum']:.4f}, entropy={head['entropy']:.4f}"
        )

    # Show borderline cases
    print(f"\n--- BORDERLINE CASES ---")
    print("Heads that barely passed:")
    borderline_passed = [
        h
        for h in passed_heads
        if h["sum"] < pipeline.extractor.sum_threshold * 1.2
        or h["entropy"] > pipeline.extractor.entropy_threshold * 0.8
    ]
    for head in sorted(borderline_passed, key=lambda x: x["sum"])[:5]:
        print(
            f"  Layer {head['layer']:2d}, Head {head['head']:2d}: "
            f"sum={head['sum']:.4f} (threshold={pipeline.extractor.sum_threshold}), "
            f"entropy={head['entropy']:.4f} (threshold={pipeline.extractor.entropy_threshold})"
        )

    print("\nHeads that barely failed:")
    borderline_failed = [
        h
        for h in failed_heads
        if (
            h["sum"] > pipeline.extractor.sum_threshold * 0.8
            and h["sum"] < pipeline.extractor.sum_threshold
        )
        or (
            h["entropy"] < pipeline.extractor.entropy_threshold * 1.2
            and h["entropy"] > pipeline.extractor.entropy_threshold
        )
    ]
    for head in sorted(borderline_failed, key=lambda x: -x["sum"])[:5]:
        reason = []
        if head["sum"] < pipeline.extractor.sum_threshold:
            reason.append(f"sum {head['sum']:.4f} < {pipeline.extractor.sum_threshold}")
        if head["entropy"] > pipeline.extractor.entropy_threshold:
            reason.append(
                f"entropy {head['entropy']:.4f} > {pipeline.extractor.entropy_threshold}"
            )
        print(
            f"  Layer {head['layer']:2d}, Head {head['head']:2d}: {', '.join(reason)}"
        )

    # Visualize distribution
    print(f"\n--- CREATING VISUALIZATION ---")
    create_filtering_visualization(
        all_heads_data,
        pipeline.extractor.sum_threshold,
        pipeline.extractor.entropy_threshold,
        keyword_to_analyze,
    )

    # Save individual attention maps if requested
    if save_all_attention_maps:
        print(f"\n--- SAVING ALL ATTENTION MAPS ---")
        save_all_layer_attention_maps(
            results,
            token_idx,
            keyword_to_analyze,
            results["image_info"]["token_grid"],
            image_path,
        )

    # Show how different thresholds would affect results
    print(f"\n--- THRESHOLD SENSITIVITY ANALYSIS ---")
    test_sum_thresholds = [0.05, 0.1, 0.15, 0.2, 0.25]
    test_entropy_thresholds = [3.0, 4.0, 5.0, 6.0, 7.0]

    print("\nEffect of different sum thresholds (with current entropy threshold):")
    for sum_thresh in test_sum_thresholds:
        passed = sum(
            1
            for h in all_heads_data
            if h["sum"] >= sum_thresh
            and h["entropy"] <= pipeline.extractor.entropy_threshold
        )
        print(
            f"  Sum threshold {sum_thresh:.2f}: {passed} heads pass ({100 * passed / len(all_heads_data):.1f}%)"
        )

    print("\nEffect of different entropy thresholds (with current sum threshold):")
    for ent_thresh in test_entropy_thresholds:
        passed = sum(
            1
            for h in all_heads_data
            if h["sum"] >= pipeline.extractor.sum_threshold
            and h["entropy"] <= ent_thresh
        )
        print(
            f"  Entropy threshold {ent_thresh:.1f}: {passed} heads pass ({100 * passed / len(all_heads_data):.1f}%)"
        )


def save_all_layer_attention_maps(results, token_idx, keyword, grid_shape, image_path):
    """Save attention visualization for all layers and heads."""
    import os
    from PIL import Image

    # Create output directory
    output_dir = f"attention_maps_{keyword}_token{token_idx}"
    os.makedirs(output_dir, exist_ok=True)

    # Load original image for reference
    original_img = Image.open(image_path).convert("RGB")

    print(f"Saving attention maps to: {output_dir}/")

    # Get image token range
    image_start, image_end = results["image_info"]["image_token_range"]
    n_image_tokens = image_end - image_start

    # Process each layer
    for layer_idx in range(36):
        print(f"  Processing layer {layer_idx}...", end="", flush=True)

        # Create figure for this layer with all heads
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.flatten()

        # Add layer title
        fig.suptitle(
            f'Layer {layer_idx} - All Heads Attention Maps\nToken: "{keyword}" at position {token_idx}',
            fontsize=16,
        )

        # Process each head
        for head_idx in range(16):
            ax = axes[head_idx]

            # Get attention for this head
            if token_idx < len(results["attentions"]):
                layer_attn = results["attentions"][token_idx][layer_idx]
                attn_to_image = (
                    layer_attn[0, head_idx, -1, image_start:image_end].cpu().numpy()
                )

                # Calculate metrics
                attn_sum = float(attn_to_image.sum())
                head_attn_norm = attn_to_image / (attn_to_image.sum() + 1e-10)
                attn_entropy = float(
                    -np.sum(head_attn_norm * np.log(head_attn_norm + 1e-10))
                )

                # Reshape to grid
                if len(attn_to_image) == grid_shape[0] * grid_shape[1]:
                    attn_grid = attn_to_image.reshape(grid_shape)

                    # Create overlay of original image with attention
                    # Resize attention to match original image aspect ratio
                    attn_resized = np.repeat(
                        np.repeat(attn_grid, 10, axis=0), 10, axis=1
                    )

                    # Resize original image to match
                    img_resized = original_img.resize(
                        (attn_resized.shape[1], attn_resized.shape[0]),
                        Image.Resampling.LANCZOS,
                    )
                    img_array = np.array(img_resized)

                    # Normalize attention for overlay
                    attn_norm = (attn_grid - attn_grid.min()) / (
                        attn_grid.max() - attn_grid.min() + 1e-10
                    )
                    attn_resized_norm = np.repeat(
                        np.repeat(attn_norm, 10, axis=0), 10, axis=1
                    )

                    # Create colored overlay
                    overlay = np.zeros_like(img_array)
                    cmap_hot = plt.cm.hot
                    attn_colored = cmap_hot(attn_resized_norm)[:, :, :3] * 255

                    # Blend original image with attention overlay
                    alpha = 0.6  # Attention overlay strength
                    blended = (1 - alpha) * img_array + alpha * attn_colored
                    blended = blended.astype(np.uint8)

                    # Show blended image
                    ax.imshow(blended)

                    # Add attention intensity indicator
                    # Create small heatmap legend in corner
                    legend_size = 20
                    legend_data = np.linspace(0, 1, legend_size).reshape(1, -1)
                    legend_ax = ax.inset_axes([0.02, 0.02, 0.3, 0.06])
                    legend_ax.imshow(legend_data, cmap="hot", aspect="auto")
                    legend_ax.set_xticks([])
                    legend_ax.set_yticks([])
                    legend_ax.set_xlabel("Low → High", fontsize=6, color="white")

                    # Color code title based on filtering
                    passed = attn_sum >= 0.1 and attn_entropy <= 5.0
                    title_color = "green" if passed else "red"

                    ax.set_title(
                        f"Head {head_idx}\nSum={attn_sum:.3f}, Ent={attn_entropy:.2f}",
                        fontsize=10,
                        color=title_color,
                        weight="bold",
                    )
                    ax.axis("off")
                else:
                    ax.text(
                        0.5,
                        0.5,
                        "Size\nMismatch",
                        ha="center",
                        va="center",
                        transform=ax.transAxes,
                        fontsize=12,
                    )
                    ax.axis("off")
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
            os.path.join(output_dir, f"layer_{layer_idx:02d}_all_heads.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print(" Done!")

    # Also save a summary grid showing only passed heads
    print("\n  Creating summary of passed heads only...", end="", flush=True)
    # Pass results to get image_path
    results_with_image_path = dict(results)
    results_with_image_path["image_path"] = image_path
    create_passed_heads_summary(
        results_with_image_path,
        token_idx,
        keyword,
        grid_shape,
        image_start,
        image_end,
        output_dir,
    )
    print(" Done!")

    # Create an overview image showing the most important heads
    print("  Creating overview of top attention heads...", end="", flush=True)
    create_attention_overview(
        results,
        token_idx,
        keyword,
        grid_shape,
        image_start,
        image_end,
        output_dir,
        original_img,
    )
    print(" Done!")

    print(f"\nAll attention maps saved to: {output_dir}/")
    print(f"  - Individual layers: layer_XX_all_heads.png")
    print(f"  - Passed heads only: passed_heads_summary.png")
    print(f"  - Top heads overview: attention_overview.png")


def create_passed_heads_summary(
    results, token_idx, keyword, grid_shape, image_start, image_end, output_dir
):
    """Create a summary showing only heads that passed filtering."""
    from PIL import Image

    # Load original image from results
    original_img = Image.open(results["image_path"]).convert("RGB")

    passed_heads = []

    # Collect all passed heads
    for layer_idx in range(36):
        if token_idx < len(results["attentions"]):
            layer_attn = results["attentions"][token_idx][layer_idx]

            for head_idx in range(16):
                attn_to_image = (
                    layer_attn[0, head_idx, -1, image_start:image_end].cpu().numpy()
                )
                attn_sum = float(attn_to_image.sum())
                head_attn_norm = attn_to_image / (attn_to_image.sum() + 1e-10)
                attn_entropy = float(
                    -np.sum(head_attn_norm * np.log(head_attn_norm + 1e-10))
                )

                if attn_sum >= 0.1 and attn_entropy <= 5.0:
                    passed_heads.append(
                        {
                            "layer": layer_idx,
                            "head": head_idx,
                            "attention": attn_to_image,
                            "sum": attn_sum,
                            "entropy": attn_entropy,
                        }
                    )

    # Sort by entropy (lower = more focused)
    passed_heads.sort(key=lambda x: x["entropy"])

    # Create visualization
    n_heads = min(len(passed_heads), 48)  # Show top 48
    n_cols = 8
    n_rows = (n_heads + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 2.5))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    fig.suptitle(
        f'Top {n_heads} Heads That Passed Filtering (with Image Overlay)\nToken: "{keyword}" (sorted by entropy)',
        fontsize=16,
    )

    for idx in range(n_rows * n_cols):
        ax = axes[idx // n_cols, idx % n_cols]

        if idx < n_heads:
            head_data = passed_heads[idx]
            attn_grid = head_data["attention"].reshape(grid_shape)

            # Create overlay
            attn_resized = np.repeat(np.repeat(attn_grid, 8, axis=0), 8, axis=1)
            img_resized = original_img.resize(
                (attn_resized.shape[1], attn_resized.shape[0]), Image.Resampling.LANCZOS
            )
            img_array = np.array(img_resized)

            # Normalize and create overlay
            attn_norm = (attn_grid - attn_grid.min()) / (
                attn_grid.max() - attn_grid.min() + 1e-10
            )
            attn_resized_norm = np.repeat(np.repeat(attn_norm, 8, axis=0), 8, axis=1)
            attn_colored = plt.cm.hot(attn_resized_norm)[:, :, :3] * 255

            # Blend
            alpha = 0.5
            blended = (1 - alpha) * img_array + alpha * attn_colored
            blended = blended.astype(np.uint8)

            ax.imshow(blended)
            ax.set_title(
                f"L{head_data['layer']} H{head_data['head']}\n"
                f"S={head_data['sum']:.3f} E={head_data['entropy']:.2f}",
                fontsize=9,
                weight="bold",
            )
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "passed_heads_summary.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def create_attention_overview(
    results,
    token_idx,
    keyword,
    grid_shape,
    image_start,
    image_end,
    output_dir,
    original_img,
):
    """Create an overview showing top heads with original image."""
    from PIL import Image

    # Collect top heads by entropy
    all_heads = []

    for layer_idx in range(36):
        if token_idx < len(results["attentions"]):
            layer_attn = results["attentions"][token_idx][layer_idx]

            for head_idx in range(16):
                attn_to_image = (
                    layer_attn[0, head_idx, -1, image_start:image_end].cpu().numpy()
                )
                attn_sum = float(attn_to_image.sum())
                head_attn_norm = attn_to_image / (attn_to_image.sum() + 1e-10)
                attn_entropy = float(
                    -np.sum(head_attn_norm * np.log(head_attn_norm + 1e-10))
                )

                if attn_sum >= 0.1 and attn_entropy <= 5.0:
                    all_heads.append(
                        {
                            "layer": layer_idx,
                            "head": head_idx,
                            "attention": attn_to_image,
                            "sum": attn_sum,
                            "entropy": attn_entropy,
                        }
                    )

    # Sort and select top heads
    all_heads.sort(key=lambda x: x["entropy"])
    top_heads = all_heads[:6]

    # Create figure
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    # Original image
    axes[0, 0].imshow(original_img)
    axes[0, 0].set_title(f'Original Image\nAnalyzing: "{keyword}"', fontsize=12)
    axes[0, 0].axis("off")

    # Aggregate attention (mean of top heads)
    if top_heads:
        aggregated = np.mean(
            [h["attention"].reshape(grid_shape) for h in top_heads], axis=0
        )

        # Create overlay for aggregated
        attn_resized = np.repeat(np.repeat(aggregated, 10, axis=0), 10, axis=1)
        img_resized = original_img.resize(
            (attn_resized.shape[1], attn_resized.shape[0]), Image.Resampling.LANCZOS
        )
        img_array = np.array(img_resized)

        attn_norm = (aggregated - aggregated.min()) / (
            aggregated.max() - aggregated.min() + 1e-10
        )
        attn_resized_norm = np.repeat(np.repeat(attn_norm, 10, axis=0), 10, axis=1)
        attn_colored = plt.cm.hot(attn_resized_norm)[:, :, :3] * 255

        alpha = 0.6
        blended = (1 - alpha) * img_array + alpha * attn_colored
        blended = blended.astype(np.uint8)

        axes[1, 0].imshow(blended)
        axes[1, 0].set_title("Aggregated\n(Mean of Top 6)", fontsize=12, weight="bold")
        axes[1, 0].axis("off")
    else:
        axes[1, 0].axis("off")

    # Individual top heads
    positions = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]

    for idx, (pos, head_data) in enumerate(zip(positions, top_heads)):
        ax = axes[pos]
        attn_grid = head_data["attention"].reshape(grid_shape)

        # Create overlay
        attn_resized = np.repeat(np.repeat(attn_grid, 10, axis=0), 10, axis=1)
        img_resized = original_img.resize(
            (attn_resized.shape[1], attn_resized.shape[0]), Image.Resampling.LANCZOS
        )
        img_array = np.array(img_resized)

        attn_norm = (attn_grid - attn_grid.min()) / (
            attn_grid.max() - attn_grid.min() + 1e-10
        )
        attn_resized_norm = np.repeat(np.repeat(attn_norm, 10, axis=0), 10, axis=1)
        attn_colored = plt.cm.hot(attn_resized_norm)[:, :, :3] * 255

        alpha = 0.6
        blended = (1 - alpha) * img_array + alpha * attn_colored
        blended = blended.astype(np.uint8)

        ax.imshow(blended)
        ax.set_title(
            f"Rank {idx + 1}: L{head_data['layer']} H{head_data['head']}\n"
            f"Sum={head_data['sum']:.3f} Ent={head_data['entropy']:.2f}",
            fontsize=10,
            weight="bold",
        )
        ax.axis("off")

    # Hide unused axes
    for idx in range(len(top_heads), 6):
        axes[positions[idx]].axis("off")

    plt.suptitle(
        f'Attention Overview - Top Heads for "{keyword}" at Token {token_idx}',
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "attention_overview.png"), dpi=150, bbox_inches="tight"
    )
    plt.close()


def create_filtering_visualization(
    all_heads_data, sum_threshold, entropy_threshold, keyword
):
    """Create visualization of the filtering process."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Extract data
    sums = [h["sum"] for h in all_heads_data]
    entropies = [h["entropy"] for h in all_heads_data]
    passed = [h["passed"] for h in all_heads_data]

    # Scatter plot
    colors = ["green" if p else "red" for p in passed]
    alphas = [0.8 if p else 0.3 for p in passed]

    for i, (s, e, c, a) in enumerate(zip(sums, entropies, colors, alphas)):
        ax1.scatter(s, e, c=c, alpha=a, s=20)

    # Add threshold lines
    ax1.axvline(
        sum_threshold,
        color="blue",
        linestyle="--",
        label=f"Sum threshold={sum_threshold}",
    )
    ax1.axhline(
        entropy_threshold,
        color="orange",
        linestyle="--",
        label=f"Entropy threshold={entropy_threshold}",
    )

    # Add shaded region for passed area
    ax1.fill_between(
        [sum_threshold, max(sums) * 1.1],
        0,
        entropy_threshold,
        alpha=0.1,
        color="green",
        label="Pass region",
    )

    ax1.set_xlabel("Attention Sum")
    ax1.set_ylabel("Attention Entropy")
    ax1.set_title(f'Attention Filtering for "{keyword}"')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Distribution by layer
    layer_passed = {}
    for head in all_heads_data:
        layer = head["layer"]
        if layer not in layer_passed:
            layer_passed[layer] = {"passed": 0, "total": 0}
        layer_passed[layer]["total"] += 1
        if head["passed"]:
            layer_passed[layer]["passed"] += 1

    layers = sorted(layer_passed.keys())
    passed_counts = [layer_passed[l]["passed"] for l in layers]
    total_counts = [layer_passed[l]["total"] for l in layers]

    ax2.bar(layers, passed_counts, label="Passed", color="green", alpha=0.7)
    ax2.bar(
        layers,
        [t - p for t, p in zip(total_counts, passed_counts)],
        bottom=passed_counts,
        label="Failed",
        color="red",
        alpha=0.7,
    )

    ax2.set_xlabel("Layer Index")
    ax2.set_ylabel("Number of Heads")
    ax2.set_title("Heads Passing Filter by Layer")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(f"filtering_analysis_{keyword}.png", dpi=150, bbox_inches="tight")
    print(f"Saved visualization to: filtering_analysis_{keyword}.png")
    plt.close()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Detailed attention filtering analysis"
    )
    parser.add_argument(
        "--save-all-attention-maps",
        action="store_true",
        help="Save visualization for all layers and heads (creates many images)",
    )
    parser.add_argument(
        "--keyword", type=str, default=None, help="Specific keyword to analyze"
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
        "--sum-threshold", type=float, default=0.1, help="Attention sum threshold"
    )
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=5.0,
        help="Attention entropy threshold",
    )

    args = parser.parse_args()

    # Initialize pipeline with specific thresholds
    pipeline = Qwen25VLAnomalyDetectionPipeline(
        device="cuda",
        sum_threshold=args.sum_threshold,
        entropy_threshold=args.entropy_threshold,
        mask_threshold=0.5,
    )

    # Run detailed analysis
    analyze_filtering_process(
        pipeline,
        args.image_path,
        args.prompt,
        keyword_to_analyze=args.keyword,
        save_all_attention_maps=args.save_all_attention_maps,
    )

    print("\n" + "=" * 80)
    print("Analysis complete!")
    print(
        "\nYou can adjust the thresholds in the pipeline initialization to see how it affects filtering."
    )
    print("Lower sum_threshold = more heads pass (more inclusive)")
    print("Higher entropy_threshold = more heads pass (more inclusive)")


if __name__ == "__main__":
    main()
