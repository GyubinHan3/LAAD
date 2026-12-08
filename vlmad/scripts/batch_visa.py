#!/usr/bin/env python3
"""Batch process VisA dataset with VLM anomaly detection.

Supports multiple model backends:
- qwen25vl: Qwen2.5-VL (default)
- qwen3vl: Qwen3-VL
- internvl3: InternVL3
"""

import argparse
import csv
import glob
import json
import os
import sys

from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vlmad.attention import get_pipeline, MODEL_REGISTRY

# Import spatial metrics analysis if needed
try:
    # These functions are defined in examples/spatial_filtering_comparison.py
    from examples.spatial_filtering_comparison import analyze_spatial_metrics

    SPATIAL_METRICS_AVAILABLE = True
except ImportError:
    SPATIAL_METRICS_AVAILABLE = False


def get_visa_samples(
    visa_root: str,
    category: str,
    defect_type: str = None,
    split: str = "test",
    use_split_csv: bool = False,
    split_csv_name: str = "1cls.csv",
):
    """Get VisA sample paths from the official VisA dataset format.

    The official VisA format structure:
        visa_root/
        ├── <category>/
        │   ├── image_anno.csv      # Contains defect type labels
        │   └── Data/
        │       ├── Images/
        │       │   ├── Normal/
        │       │   └── Anomaly/
        │       └── Masks/
        │           └── Anomaly/
        └── split_csv/
            └── 1cls.csv            # Train/test splits

    Args:
        visa_root: Root directory of VisA dataset
        category: Category name (e.g., 'capsules', 'pcb1')
        defect_type: Filter by specific defect type (optional)
        split: 'train', 'test', or 'all' (default: 'test')
        use_split_csv: Use split_csv for train/test filtering (default: False)
        split_csv_name: Name of split CSV file (default: '1cls.csv')

    Returns:
        List of sample dictionaries with path, category, defect_type, label, and mask_path
    """
    samples = []

    # Path to category's annotation CSV
    anno_csv_path = os.path.join(visa_root, category, "image_anno.csv")

    if use_split_csv:
        # Use split_csv for train/test split information
        split_csv_path = os.path.join(visa_root, "split_csv", split_csv_name)
        samples = _get_samples_from_split_csv(
            visa_root, category, split_csv_path, anno_csv_path, defect_type, split
        )
    else:
        # Use image_anno.csv directly (all samples treated as test)
        samples = _get_samples_from_anno_csv(visa_root, category, anno_csv_path, defect_type)

    return samples


def _get_samples_from_anno_csv(
    visa_root: str, category: str, anno_csv_path: str, defect_type: str = None
):
    """Get samples from image_anno.csv file."""
    samples = []

    if not os.path.exists(anno_csv_path):
        print(f"Warning: Annotation CSV not found at {anno_csv_path}")
        # Fallback to directory-based discovery
        return _get_samples_from_directory(visa_root, category, defect_type)

    with open(anno_csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_rel_path = row["image"]
            label = row["label"].lower()
            mask_rel_path = row.get("mask", "")

            # Determine if this is a normal or anomaly sample
            is_normal = label == "normal"
            sample_defect_type = "good" if is_normal else label

            # Filter by defect type if specified
            if defect_type:
                if defect_type.lower() == "good" and not is_normal:
                    continue
                elif defect_type.lower() != "good" and sample_defect_type != defect_type.lower():
                    continue

            # Build full paths
            image_path = os.path.join(visa_root, image_rel_path)
            mask_path = os.path.join(visa_root, mask_rel_path) if mask_rel_path else None

            if os.path.exists(image_path):
                samples.append(
                    {
                        "path": image_path,
                        "category": category,
                        "defect_type": sample_defect_type,
                        "label": "good" if is_normal else "defect",
                        "mask_path": mask_path,
                    }
                )

    return samples


def _get_samples_from_split_csv(
    visa_root: str,
    category: str,
    split_csv_path: str,
    anno_csv_path: str,
    defect_type: str = None,
    split: str = "test",
):
    """Get samples using split_csv for train/test filtering, with defect types from anno_csv."""
    samples = []

    # First, build a mapping from image path to defect type from anno_csv
    defect_type_map = {}
    if os.path.exists(anno_csv_path):
        with open(anno_csv_path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                image_rel_path = row["image"]
                label = row["label"].lower()
                defect_type_map[image_rel_path] = "good" if label == "normal" else label

    if not os.path.exists(split_csv_path):
        print(f"Warning: Split CSV not found at {split_csv_path}")
        return _get_samples_from_anno_csv(visa_root, category, anno_csv_path, defect_type)

    with open(split_csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Filter by category
            if row["object"] != category:
                continue

            # Filter by split
            if split != "all" and row["split"] != split:
                continue

            image_rel_path = row["image"]
            label = row["label"].lower()
            mask_rel_path = row.get("mask", "")

            # Get specific defect type from anno_csv, fall back to generic label
            is_normal = label == "normal"
            sample_defect_type = defect_type_map.get(
                image_rel_path, "good" if is_normal else "anomaly"
            )

            # Filter by defect type if specified
            if defect_type:
                if defect_type.lower() == "good" and not is_normal:
                    continue
                elif defect_type.lower() != "good" and sample_defect_type != defect_type.lower():
                    continue

            # Build full paths
            image_path = os.path.join(visa_root, image_rel_path)
            mask_path = os.path.join(visa_root, mask_rel_path) if mask_rel_path else None

            if os.path.exists(image_path):
                samples.append(
                    {
                        "path": image_path,
                        "category": category,
                        "defect_type": sample_defect_type,
                        "label": "good" if is_normal else "defect",
                        "mask_path": mask_path,
                    }
                )

    return samples


def _get_samples_from_directory(visa_root: str, category: str, defect_type: str = None):
    """Fallback: Get samples by scanning directory structure."""
    samples = []
    category_dir = os.path.join(visa_root, category, "Data", "Images")

    # Normal samples
    if defect_type is None or defect_type.lower() == "good":
        normal_dir = os.path.join(category_dir, "Normal")
        for ext in ["*.JPG", "*.jpg", "*.png", "*.PNG"]:
            for path in glob.glob(os.path.join(normal_dir, ext)):
                samples.append(
                    {
                        "path": path,
                        "category": category,
                        "defect_type": "good",
                        "label": "good",
                        "mask_path": None,
                    }
                )

    # Anomaly samples
    if defect_type is None or defect_type.lower() != "good":
        anomaly_dir = os.path.join(category_dir, "Anomaly")
        mask_dir = os.path.join(visa_root, category, "Data", "Masks", "Anomaly")
        for ext in ["*.JPG", "*.jpg", "*.png", "*.PNG"]:
            for path in glob.glob(os.path.join(anomaly_dir, ext)):
                # Try to find corresponding mask
                basename = os.path.splitext(os.path.basename(path))[0]
                mask_path = os.path.join(mask_dir, f"{basename}.png")
                if not os.path.exists(mask_path):
                    mask_path = None

                samples.append(
                    {
                        "path": path,
                        "category": category,
                        "defect_type": defect_type if defect_type else "anomaly",
                        "label": "defect",
                        "mask_path": mask_path,
                    }
                )

    return samples


def get_prompt_for_category(category: str) -> str:
    """Get appropriate prompt for each VisA category using detailed defect descriptions."""

    # Try to import the detailed prompt definitions
    try:
        # Add clustering directory to path if needed
        clustering_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "clustering",
        )
        if clustering_path not in sys.path:
            sys.path.append(clustering_path)
        from prompt import visa_prompt
    except ImportError:
        # Define the prompts inline if import fails
        # Keys match actual folder names in VisA dataset (lowercase)
        visa_prompt = {
            "pcb1": """**bent** : The pin is deformed or bent from its original shape
**melt** : Solder is melted excessively, causing defects such as shorts, bridges, or splashes of solder in inappropriate areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : Some components on the PCB are absent or missing""",
            "pcb2": """**bent** : The pin is deformed or bent from its original shape
**melt** : Solder is melted excessively, causing defects such as shorts, bridges, or splashes of solder in inappropriate areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : Some components on the PCB are absent or missing""",
            "pcb3": """**bent** : The pins or attached components are deformed or bent out of shape
**melt** : Solder is melted improperly, causing shorts, bridges, or splashes of solder in unintended areas
**scratch** : Visible scratch marks are present on the PCB surface
**missing** : One or more components on the PCB are missing""",
            "pcb4": """**burnt** : There are burnt areas on the board
**dirt** : There are dirty or contaminated areas
**damage** : There are damaged parts on the PCB
**missing** : Some components are missing from the PCB
**scratch** : There are scratch marks on the PCB
**wrong place** : A component is assembled in the wrong position
**extra** : Foreign substances or extra components are attached to the PCB""",
            "capsules": """**bubble** : There are bubbles present on the capsule surface
**discolor** : Inappropriate discoloration is found on the capsule
**scratch** : There are scratches on the capsule surface
**leak** : The contents of the capsule are leaking out
**misshape** : The capsule is deformed, appearing swollen, compressed, or misshapen beyond its typical form""",
            "candle": """**chunk of wax missing** : There is a part missing from the wax, leaving a noticeable dent
**foreign particles on candle** : Impurities are mixed into the candle, resulting in foreign particles being present
**different colour spot** : A spot of a different color is visible on the wax surface
**damaged corner of packaging** : The packaging at the edge of the candle is damaged
**weird candle wick** : The candle wick is either too short, too long, or not positioned at the center
**wax melded out of the candle** : There is a melted area where the wax has flowed out of the candle
**extra wax in candle** : Additional wax is smeared onto the candle, appearing as excess material""",
            "macaroni1": """**chip around edge and corner** : The edge or corner of the object is chipped or broken
**small scratches** : There are visible scratch marks on the surface
**different colour spot** : A spot with a distinctly different color is present
**middle breakage** : There is a broken area located in the middle section
**similar colour spot** : A spot with a similar color tone to the macaroni is observed
**small cracks** : Small cracks are present on the surface""",
            "macaroni2": """**breakage down the middle** : There is a broken area inside with a hole in the middle
**small scratches** : There are visible scratch marks
**color spot similar to the object** : There are spots that are similar in color to the macaroni itself
**different color spot** : There are spots of a different color present
**small chip around edge** : The edge is chipped and damaged at the corner
**small cracks** : There are visible cracks or broken areas""",
            "cashew": """**burnt** : Burnt or scorched areas are present
**corner or edge breakage** : Chipped or broken edges or corners
**different colour spot** : Presence of spots with different colors
**middle breakage** : Broken or damaged areas in the middle section
**small holes** : Visible small holes on the surface
**same colour spot** : Presence of spots with similar colors
**small scratches** : Scratch marks are visible
**stuck together** : Multiple cashews are stuck together""",
            "chewinggum": """**chunk of gum missing** : A portion of the gum is missing
**corner missing** : The corner of the gum is missing
**scratches** : There are scratch marks
**small cracks** : There are small cracks
**similar colour spot** : There is a spot of similar colour""",
            "fryum": """**burnt** : Burnt areas are present, showing signs of scorching or charring
**similar colour spot** : Spots with similar color appear on the surface
**corner or edge breakage** : There is breakage or chipping along the corner or edge
**middle breakage** : A broken or cracked area is visible in the middle section
**small scratches** : Small scratch marks can be observed
**different colour spot** : Spots with different colors are present, differing from the base color
**fryum stuck together** : Multiple fryums are stuck together, forming an unintended cluster""",
            "pipe_fryum": """**burnt** : Burnt marks or signs of scorching are present
**corner and edge breakage** : Chipped or broken areas are observed along the corners or edges
**different colour spot** : Spots of a different color are visible
**small scratches** : There are visible scratch marks
**small cracks** : Cracks or fractures are present
**middle breakage** : There is a breakage located near the center
**similar colour spot** : Spots with a color similar to the surrounding area are visible
**stuck together** : Multiple pipe fryums are stuck together""",
        }

    # Base instruction template
    instruction_template = """Analyze this image for anomaly detection. This {category} should be in perfect condition without any damage, flaw, defect, scratch, hole or broken part.

Possible anomaly types:
{defect_descriptions}

Carefully examine the image and determine if it contains any anomalies. If anomalies are found, identify which specific type(s) are present. If no anomalies are detected, classify it as 'Good'."""

    # Get the defect descriptions for this category
    if category in visa_prompt:
        defect_descriptions = visa_prompt[category]
        # Add Good description if not present
        if not defect_descriptions.startswith("**Good**"):
            defect_descriptions = f"**Good** : The {category} is in perfect condition with no visible defects.\n{defect_descriptions}"
        prompt = instruction_template.format(
            category=category, defect_descriptions=defect_descriptions
        )
    else:
        # Fallback to simple prompt if category not found
        prompt = f"Carefully inspect this {category} for any defects or anomalies. Identify specific defect types if present, otherwise classify as 'Good'."

    return prompt


def main():
    parser = argparse.ArgumentParser(description="Batch process VisA dataset")
    parser.add_argument(
        "--visa-root",
        type=str,
        default="data/visa",
        help="Root directory of VisA dataset (official format)",
    )
    parser.add_argument("--category", type=str, required=True, help="VisA category to process")
    parser.add_argument(
        "--defect-type", type=str, default=None, help="Specific defect type (optional)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "test", "all"],
        help="Data split to use (default: test)",
    )
    parser.add_argument(
        "--use-split-csv",
        action="store_true",
        help="Use split_csv for train/test filtering instead of image_anno.csv",
    )
    parser.add_argument(
        "--split-csv-name",
        type=str,
        default="1cls.csv",
        help="Name of split CSV file (default: 1cls.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="visa_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to process",
    )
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
        default=0,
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
    samples = get_visa_samples(
        args.visa_root,
        args.category,
        args.defect_type,
        split=args.split,
        use_split_csv=args.use_split_csv,
        split_csv_name=args.split_csv_name,
    )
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
                    max_new_tokens=50,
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
                    max_new_tokens=50,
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
