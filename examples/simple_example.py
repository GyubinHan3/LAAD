#!/usr/bin/env python3
"""Simple example of using Qwen2.5-VL for anomaly detection with attention analysis."""

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vlmad.attention import Qwen25VLAnomalyDetectionPipeline
from vlmad.visualization.qwen_attention_viz import create_summary_visualization


def main():
    # Initialize pipeline
    pipeline = Qwen25VLAnomalyDetectionPipeline(
        model_name="Qwen/Qwen2.5-VL-3B-Instruct",
        device="cuda",
        sum_threshold=0.5,
        entropy_threshold=2.0,
        mask_threshold=0.05,
    )

    # Example image and prompt
    image_path = "/datasets2/mvtec/hazelnut/test/crack/005.png"
    prompt = "Analyze this image for any defects, cracks, or anomalies. Describe what you see."

    # Process image
    print(f"Processing: {image_path}")
    results = pipeline.process_image(
        image_path=image_path, prompt=prompt, max_new_tokens=50, analyze_attention=True
    )

    # Print results
    print(f"\nGenerated text: {results['generated_text']}")
    print(f"\nDefect tokens found: {results.get('defect_token_positions', {})}")

    # Print attention analysis summary
    if "attention_analyses" in results:
        print("\nAttention analysis summary:")
        for keyword, analyses in results["attention_analyses"].items():
            print(f"\n  Keyword '{keyword}':")
            for analysis in analyses[:1]:  # First occurrence
                print(f"    Token position: {analysis['token_position']}")
                print(f"    Token text: '{analysis['token_text']}'")
                print(
                    f"    Number of significant layers: {len(analysis['attention_analysis'])}"
                )

                # Show which layers and heads passed filtering
                print(
                    f"\n    Layers and heads that passed filtering (sum >= {pipeline.extractor.sum_threshold}, entropy <= {pipeline.extractor.entropy_threshold}):"
                )

                # Group by similar characteristics for readability
                layers_by_characteristics = {}

                for layer_data in analysis["attention_analysis"][
                    :10
                ]:  # Show first 10 layers
                    layer_idx = layer_data["layer_idx"]
                    heads_info = []

                    for head_data in layer_data["heads"]:
                        head_idx = head_data["head_idx"]
                        metrics = head_data["metrics"]
                        heads_info.append(
                            f"H{head_idx} (sum={metrics['sum']:.3f}, ent={metrics['entropy']:.2f})"
                        )

                    # Create a summary for this layer
                    layer_summary = f"Layer {layer_idx}: {len(layer_data['heads'])} heads - {', '.join(heads_info[:3])}"
                    if len(heads_info) > 3:
                        layer_summary += f" ... and {len(heads_info) - 3} more"

                    print(f"      {layer_summary}")

                if len(analysis["attention_analysis"]) > 10:
                    print(
                        f"      ... and {len(analysis['attention_analysis']) - 10} more layers"
                    )

                # Show statistics about filtering
                total_heads_analyzed = 36 * 16  # 36 layers * 16 heads
                total_heads_passed = sum(
                    len(layer["heads"]) for layer in analysis["attention_analysis"]
                )
                print(f"\n    Filtering statistics:")
                print(f"      Total heads analyzed: {total_heads_analyzed}")
                print(
                    f"      Heads passed filtering: {total_heads_passed} ({100 * total_heads_passed / total_heads_analyzed:.1f}%)"
                )

                # Show distribution across layers
                layer_distribution = {}
                for layer_data in analysis["attention_analysis"]:
                    layer_idx = layer_data["layer_idx"]
                    layer_range = f"{(layer_idx // 6) * 6}-{(layer_idx // 6) * 6 + 5}"
                    layer_distribution[layer_range] = layer_distribution.get(
                        layer_range, 0
                    ) + len(layer_data["heads"])

                print(f"      Distribution by layer groups:")
                for layer_range in sorted(layer_distribution.keys()):
                    print(
                        f"        Layers {layer_range}: {layer_distribution[layer_range]} heads"
                    )

    # Save results
    output_dir = "example_output"
    pipeline.save_results(results, output_dir)

    # Create visualizations
    create_summary_visualization(results, output_dir)
    print(f"\nResults saved to: {output_dir}/")


if __name__ == "__main__":
    main()
