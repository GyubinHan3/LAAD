#!/usr/bin/env python3
"""Batch process MVTec dataset with VLM anomaly detection.

Supports multiple model backends:
- qwen25vl: Qwen2.5-VL (default)
- qwen3vl: Qwen3-VL
- internvl3: InternVL3
"""

import os
import sys
import glob
import argparse
from tqdm import tqdm
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vlmad.attention import get_pipeline, MODEL_REGISTRY

# Import spatial metrics analysis if needed
try:
    # These functions are defined in examples/spatial_filtering_comparison.py
    from examples.spatial_filtering_comparison import (
        analyze_spatial_metrics,
        print_metric_statistics,
        print_best_heads_by_metric,
    )

    SPATIAL_METRICS_AVAILABLE = True
except ImportError:
    SPATIAL_METRICS_AVAILABLE = False


def get_mvtec_samples(mvtec_root: str, category: str, defect_type: str = None):
    """Get MVTec sample paths."""
    samples = []

    if defect_type:
        # Specific defect type
        pattern = os.path.join(mvtec_root, category, "test", defect_type, "*.png")
        paths = glob.glob(pattern)
        for path in paths:
            samples.append(
                {
                    "path": path,
                    "category": category,
                    "defect_type": defect_type,
                    "label": "defect",
                }
            )
    else:
        # All test samples
        # Good samples
        good_pattern = os.path.join(mvtec_root, category, "test", "good", "*.png")
        for path in glob.glob(good_pattern):
            samples.append(
                {
                    "path": path,
                    "category": category,
                    "defect_type": "good",
                    "label": "good",
                }
            )

        # Defect samples
        defect_dirs = glob.glob(os.path.join(mvtec_root, category, "test", "*"))
        for defect_dir in defect_dirs:
            if os.path.basename(defect_dir) == "good":
                continue
            defect_type = os.path.basename(defect_dir)
            for path in glob.glob(os.path.join(defect_dir, "*.png")):
                samples.append(
                    {
                        "path": path,
                        "category": category,
                        "defect_type": defect_type,
                        "label": "defect",
                    }
                )

    return samples


def get_prompt_for_category(category: str) -> str:
    """Get appropriate prompt for each MVTec category using detailed defect descriptions."""

    # Try to import the detailed prompt definitions
    try:
        # Add clustering directory to path if needed
        clustering_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "clustering",
        )
        if clustering_path not in sys.path:
            sys.path.append(clustering_path)
        from prompt import mvtec_ad_prompt

        use_detailed_prompts = True
    except ImportError:
        use_detailed_prompts = False
        # Define the prompts inline if import fails
        mvtec_ad_prompt = {
            "leather": """**Good** : The leather is in perfect condition with no visible defects.
**Color** : The leather has discoloration, uneven shading, or unexpected color variations.
**Cut** : The leather surface has visible cuts, slits, or sharp-edged damage.
**Fold** : The leather has creases or folds that affect its smoothness.
**Glue** : Excess glue or adhesive residue is visible on the leather surface.
**Poke** : The leather has small punctures or holes.""",
            "bottle": """**Broken_Large** : The bottle displays severe damage. This includes large, prominent cracks that may extend over significant portions of the bottle, major deformations, or missing parts that compromise the overall structure.
**Broken_Small** : The bottle exhibits subtle structural imperfections. Look for fine, hairline cracks, minor dents, or slight deformations that do not entirely break the bottle's integrity but are still abnormal.
**Contamination** : The bottle shows signs of external foreign matter. This could be dust, smudges, liquid stains, or any unwanted marks that alter the clean surface of the bottle.
**Good** : The bottle is in excellent condition with a smooth, uniform appearance, free from any structural damage or contamination.""",
            "hazelnut": """**Good** : The hazelnut is in perfect condition with no visible defects.
**Crack** : The hazelnut shell has visible cracks or fractures.
**Cut** : The hazelnut is partially sliced or has unnatural cuts.
**Hole** : There is a hole in the hazelnut shell, possibly caused by external damage or pests.
**Print** : The hazelnut has unwanted markings, stains, or imprints on its surface.""",
            "cable": """**Good** : The cable is in perfect condition with no visible defects.
**Bent_Wire** : The wire inside the cable is bent or deformed abnormally.
**Swap** : The internal wires are swapped or misaligned.
**Combined** : Two or more wires are merged together incorrectly.
**Cut_Inner_Insulation** : The inner insulation of the wire is damaged or cut.
**Cut_Outer_Insulation** : The outer protective insulation of the cable is damaged or cut.
**Missing_Cable** : The entire cable is missing.
**Missing_Wire** : One or more internal wires are missing inside the cable.
**Poke_Insulation** : The insulation has punctures or holes, exposing the internal wire.""",
            "capsule": """**Good** : The capsule is in perfect condition with no visible defects.
**Crack** : The capsule has visible cracks or fractures on its surface.
**Faulty_Imprint** : The text or marking on the capsule is incomplete, smudged, or incorrectly printed.
**Poke** : The capsule surface has small punctures or holes.
**Scratch** : The capsule surface has noticeable scratches or abrasions.
**Squeeze** : The capsule is deformed due to external pressure, causing it to be misshapen.""",
            "carpet": """**Good** : The carpet is in perfect condition with no visible defects.
**Color** : The carpet has discoloration, fading, or inconsistent color patches.
**Cut** : The carpet has visible cuts or slits.
**Hole** : There is a hole in the carpet where the material is missing.
**Metal_Contamination** : Foreign metallic objects or particles are embedded in the carpet.
**Thread** : Loose, frayed, or missing threads are present on the carpet surface.""",
            "grid": """**Good** : The grid is in perfect condition with no visible defects.
**Bent** : The grid structure is deformed, with noticeable bending or warping.
**Broken** : One or more parts of the grid are fractured, snapped, or missing.
**Glue** : Excess glue or adhesive is visible on the grid.
**Metal_Contamination** : Foreign metallic objects or particles are present on the grid.
**Thread** : Loose or stray threads are attached to the grid.""",
            "metal_nut": """**Good** : The metal nut is in perfect condition with no visible defects.
**Bent** : The metal nut is deformed or misshapen due to external force.
**Color** : The metal nut has discoloration, rust, or an inconsistent surface finish.
**Flip** : The metal nut is positioned incorrectly, showing the wrong side or orientation.
**Scratch** : The metal nut has visible scratches, abrasions, or surface damage.""",
            "pill": """**Color** : The pill has discoloration, fading, or inconsistent color patches.
**Combined** : Multiple pills are stuck together or fused, forming an irregular shape.
**Contamination** : The pill has foreign substances such as dust, dirt, or liquid stains.
**Crack** : The pill has visible cracks, fractures, or broken parts.
**Faulty_Imprint** : The imprint on the pill is missing, distorted, or unclear.
**Good** : The pill is in perfect condition with no visible defects.
**Pill_Type** : The detected pill does not match the expected shape, size, or marking of the correct pill type.
**Scratch** : The pill has surface scratches or abrasions.""",
            "screw": """**Good** : The screw is in perfect condition with no visible defects.
**Manipulated_Front** : The front part of the screw, including the head, shows signs of manipulation or deformation.
**Scratch_Head** : The head of the screw has visible scratches, dents, or surface damage.
**Scratch_Neck** : The neck or shaft of the screw has visible scratches, abrasions, or surface damage.
**Thread_Side** : The sides of the screw's threads show irregularities, such as missing or damaged thread lines.
**Thread_Top** : The top portion of the screw's threads has visible damage or wear, possibly causing issues with threading.""",
            "tile": """**Crack** : The tile has visible cracks or fractures that compromise its structure.
**Glue_Strip** : There is excess glue or adhesive residue visible on the surface of the tile, often in strip-like formations.
**Good** : The tile is in perfect condition with no visible defects.
**Gray_Stroke** : The tile has a gray stroke, line, or stain, which could be due to surface contamination or manufacturing defects.
**Oil** : The tile has visible oil stains or greasy marks on the surface.
**Rough** : The tile has an uneven, rough surface, possibly due to manufacturing issues or wear.""",
            "toothbrush": """**Defective** : The toothbrush has visible defects, such as bent bristles, missing or broken parts, or other physical damage.
**Good** : The toothbrush is in perfect condition with no visible defects.""",
            "transistor": """**Bent_Lead** : The leads (wires) of the transistor are bent or misshapen, compromising the component's functionality.
**Cut_Lead** : One or more leads of the transistor are cut, broken, or shortened, which could prevent proper electrical connection.
**Damaged_Case** : The outer casing of the transistor is cracked, chipped, or broken, which could expose internal components or compromise the structure.
**Good** : The transistor is in perfect condition with no visible defects.
**Misplaced** : The leads or internal components are incorrectly positioned, misaligned, or not properly assembled.""",
            "wood": """**Color** : The wood has uneven color, discoloration, fading, or visible color patches that are not part of the normal pattern.
**Combined** : Two or more pieces of wood are improperly joined or fused together, creating an irregular shape or seam.
**Good** : The wood is in perfect condition with no visible defects.
**Hole** : There are visible holes, gaps, or missing sections of the wood, compromising its structure.
**Liquid** : The wood has visible liquid stains or wetness, such as water, oil, or other fluids on the surface.
**Scratch** : The wood has surface scratches, abrasions, or marks from handling or external factors.""",
            "zipper": """**Broken_Teeth** : The teeth of the zipper are broken or chipped, preventing proper closure.
**Combined** : The zipper teeth are misaligned or the slider is improperly positioned, causing it to not function properly.
**Fabric_Border** : The fabric around the zipper is damaged, frayed, or torn.
**Fabric_Interior** : The inner fabric of the zipper area is damaged or worn, affecting its functionality or appearance.
**Good** : The zipper is in perfect condition with no visible defects.
**Rough** : The zipper feels rough to the touch due to uneven teeth or damage that causes difficulty in sliding.
**Split_Teeth** : Some of the zipper teeth have split, causing a gap between them, which affects proper engagement.
**Squeezed_Teeth** : The zipper teeth are squeezed together, preventing them from properly engaging or meshing.""",
        }

    # Base instruction template
    instruction_template = """Analyze this image for anomaly detection. This {category} should be in perfect condition without any damage, flaw, defect, scratch, hole or broken part.

Possible anomaly types:
{defect_descriptions}

Carefully examine the image and determine if it contains any anomalies. If anomalies are found, identify which specific type(s) are present. If no anomalies are detected, classify it as 'Good'."""

    # Get the defect descriptions for this category
    if category in mvtec_ad_prompt:
        defect_descriptions = mvtec_ad_prompt[category]
        prompt = instruction_template.format(
            category=category, defect_descriptions=defect_descriptions
        )
    else:
        # Fallback to simple prompt if category not found
        prompt = f"Carefully inspect this {category} for any defects or anomalies. Identify specific defect types if present, otherwise classify as 'Good'."

    return prompt


def main():
    parser = argparse.ArgumentParser(description="Batch process MVTec dataset")
    parser.add_argument(
        "--mvtec-root",
        type=str,
        default="/datasets2/mvtec",
        help="Root directory of MVTec dataset",
    )
    parser.add_argument("--category", type=str, required=True, help="MVTec category to process")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    parser.add_argument(
        "--model-type",
        type=str,
        default="qwen25vl",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model type to use (qwen25vl, qwen3vl, internvl3)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Custom prompt for analysis (overrides category-specific prompt)",
    )
    parser.add_argument(
        "--keyword",
        type=str,
        default=None,
        help="Specific keyword to analyze in attention",
    )
    parser.add_argument("--sum-threshold", type=float, default=0.1, help="Attention sum threshold")
    parser.add_argument(
        "--entropy-threshold",
        type=float,
        default=3.0,
        help="Attention entropy threshold",
    )
    parser.add_argument(
        "--save-cache",
        action="store_true",
        help="Save computed attention and metrics to cache",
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
        help="Threshold for binarizing attention maps",
    )
    parser.add_argument(
        "--edge-ignore",
        type=int,
        default=3,
        help="Number of patches to ignore from each edge during metric calculation",
    )
    parser.add_argument(
        "--analyze-spatial-metrics",
        action="store_true",
        help="Perform spatial metrics analysis on attention maps",
    )

    args = parser.parse_args()

    # Initialize pipeline using factory function
    print(f"Initializing {args.model_type} pipeline...")
    pipeline = get_pipeline(
        args.model_type,
        device=args.device,
        sum_threshold=args.sum_threshold,
        entropy_threshold=args.entropy_threshold,
    )

    # Get samples
    samples = get_mvtec_samples(args.mvtec_root, args.category, args.defect_type)
    if args.max_samples:
        samples = samples[: args.max_samples]

    print(f"Found {len(samples)} samples to process")

    # Get prompt for category or use custom prompt
    if args.prompt:
        prompt = args.prompt
    else:
        prompt = get_prompt_for_category(args.category)
    print(f"Using prompt: {prompt}")

    # Check if spatial metrics analysis is available
    if args.analyze_spatial_metrics and not SPATIAL_METRICS_AVAILABLE:
        print("\nWARNING: Spatial metrics analysis requested but not available.")
        print("Make sure the spatial_filtering_comparison module is in the correct path.")
        args.analyze_spatial_metrics = False

    # Process samples
    output_base = os.path.join(args.output_dir, args.category)
    os.makedirs(output_base, exist_ok=True)

    results_summary = []

    for idx, sample in enumerate(tqdm(samples, desc="Processing samples")):
        try:
            # Create output directory
            sample_name = f"{sample['defect_type']}_{os.path.basename(sample['path'])[:-4]}"
            output_dir = os.path.join(output_base, sample_name)

            # Perform spatial metrics analysis if requested
            if args.analyze_spatial_metrics and SPATIAL_METRICS_AVAILABLE:
                print(f"\nAnalyzing spatial metrics for {sample['path']}...")

                all_metrics = analyze_spatial_metrics(
                    pipeline=pipeline,
                    image_path=sample["path"],
                    prompt=prompt,
                    keyword_to_analyze=args.keyword,
                    save_all_attention_maps=False,
                    use_cache=args.use_cache,
                    save_cache_flag=args.save_cache,
                    binarize=args.binarize,
                    binarize_threshold=args.binarize_threshold,
                    output_dir=output_dir,
                    edge_ignore=args.edge_ignore,
                )

                # Save spatial metrics summary
                if all_metrics:
                    metrics_summary_path = os.path.join(output_dir, "spatial_metrics_summary.json")
                    with open(metrics_summary_path, "w") as f:
                        # Convert numpy arrays to lists for JSON serialization
                        metrics_for_json = []
                        for m in all_metrics:
                            m_copy = m.copy()
                            m_copy.pop("attention_map", None)  # Remove attention map array
                            metrics_for_json.append(m_copy)
                        json.dump(metrics_for_json, f, indent=2)
            else:
                # Standard processing
                results = pipeline.process_image(
                    image_path=sample["path"],
                    prompt=prompt,
                    max_new_tokens=128,
                    analyze_attention=True,
                )

                # Save results
                pipeline.save_results(results, output_dir, save_attention=False)

            # Get results for summary
            if args.analyze_spatial_metrics and SPATIAL_METRICS_AVAILABLE:
                # Extract info from spatial metrics analysis
                results = pipeline.process_image(
                    image_path=sample["path"],
                    prompt=prompt,
                    max_new_tokens=128,
                    analyze_attention=False,  # Already analyzed above
                )

            # Add to summary
            results_summary.append(
                {
                    "sample": sample,
                    "generated_text": results["generated_text"],
                    "defect_tokens": list(results.get("defect_token_positions", {}).keys()),
                    "n_masks": len(results.get("segmentation_masks", {})),
                    "spatial_metrics_analyzed": args.analyze_spatial_metrics
                    and SPATIAL_METRICS_AVAILABLE,
                }
            )

        except Exception as e:
            print(f"\nError processing {sample['path']}: {str(e)}")
            results_summary.append({"sample": sample, "error": str(e)})

    # Save summary
    summary_path = os.path.join(output_base, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results_summary, f, indent=2)

    print(f"\nProcessing complete. Results saved to: {output_base}")
    print(f"Summary saved to: {summary_path}")

    # Print statistics
    n_correct = sum(
        1
        for r in results_summary
        if "defect_tokens" in r
        and (
            (r["sample"]["label"] == "defect" and r["defect_tokens"])
            or (r["sample"]["label"] == "good" and not r["defect_tokens"])
        )
    )

    print(
        f"\nSimple accuracy: {n_correct}/{len(results_summary)} "
        f"({100 * n_correct / len(results_summary):.1f}%)"
    )


if __name__ == "__main__":
    main()
