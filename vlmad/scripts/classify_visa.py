#!/usr/bin/env python3
"""Batch classification script for VisA dataset using VLMs.

This script processes VisA images to extract logit scores and confidence features
for anomaly classification, similar to the clustering approach.

Supports multiple model backends:
- qwen25vl: Qwen2.5-VL (default)
- qwen3vl: Qwen3-VL
- internvl3: InternVL3
"""

import os
import sys
import glob
import argparse
import csv
from tqdm import tqdm
from typing import List, Dict, Tuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from vlmad.attention import get_classification_pipeline, MODEL_REGISTRY
from vlmad.attention.token_mappings import (
    get_token_ids_for_category,
    get_all_categories,
)


# Prompt variants for ensemble
PROMPT_VARIANTS = [
    (
        "You are an expert anomaly-detection analyst.",
        "Inspect the following image. Anomaly types: {}\n\nDecide whether the sample is Good or which defect applies.",
    ),
    (
        "Act as a seasoned visual-inspection engineer.",
        "Below is a product photo. Possible defects: {}\n\nState the defect or return Good.",
    ),
    (
        "You are an experienced quality-control inspector.",
        "Carefully classify this image. Defect categories:\n{}\n\nReply with the defect name or Good.",
    ),
    (
        "You are Expert Anomaly Detection Analyst, you are given a normal sample and a sample with potential anomaly, you need to determine whether and which anomaly type it belongs to.",
        "And this is a photo you need to classify for anomaly detection, which should be in perfect condition without any damage, flaw, defect, scratch, hole or broken part.\n\nAnomaly Types:\n{}\nDetermine whether this photo contains any anomalies or defects. If yes, then answer which anomalies are detected and give specific reasons. If no, classify it as 'Good' type.",
    ),
]


def get_visa_samples(visa_root: str, category: str, mode: str = "test") -> List[Dict]:
    """Get VisA sample paths for a category and mode.

    Args:
        visa_root: Root directory of VisA dataset
        category: Category name
        mode: 'train' or 'test'

    Returns:
        List of sample dictionaries with paths and labels
    """
    samples = []

    # Good samples
    good_pattern = os.path.join(visa_root, category, mode, "good", "*.JPG")
    for path in glob.glob(good_pattern):
        samples.append(
            {
                "path": path,
                "category": category,
                "defect_type": "good",
                "label": "normal",
            }
        )

    if mode == "test":
        # Defect samples (only in test set)
        defect_dirs = glob.glob(os.path.join(visa_root, category, mode, "*"))
        for defect_dir in defect_dirs:
            if os.path.basename(defect_dir) == "good":
                continue
            defect_type = os.path.basename(defect_dir)
            for path in glob.glob(os.path.join(defect_dir, "*.JPG")):
                samples.append(
                    {
                        "path": path,
                        "category": category,
                        "defect_type": defect_type,
                        "label": "anomaly",
                    }
                )

    return samples


def get_defect_descriptions(category: str) -> str:
    """Get defect descriptions for a category from clustering prompt definitions."""
    try:
        # Try to import from clustering module
        clustering_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "clustering",
        )
        if clustering_path not in sys.path:
            sys.path.append(clustering_path)
        from prompt import visa_prompt

        return visa_prompt.get(category, "")
    except ImportError:
        # Fallback to basic descriptions
        token_ids = get_token_ids_for_category("visa", category)
        if token_ids:
            keywords = [k for k in token_ids.keys() if k != "Good"]
            return f"Possible defects: {', '.join(keywords)}"
        return ""


def main():
    parser = argparse.ArgumentParser(description="Classify VisA dataset for anomaly detection")
    parser.add_argument(
        "--visa-root",
        type=str,
        default="/datasets2/visa",
        help="Root directory of VisA dataset",
    )
    parser.add_argument(
        "--category",
        type=str,
        default=None,
        help="Specific category to process (if None, process all)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="classification_results",
        help="Output directory for CSV files",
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
        "--model",
        type=str,
        default=None,
        help="Model name to use (optional, uses default for model-type if not specified)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (optional, uses default for model-type if not specified)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (optional, uses default for model-type if not specified)",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Temperature for logit scaling"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["train", "test", "both"],
        help="Which data split to process",
    )
    parser.add_argument(
        "--use-reference",
        action="store_true",
        help="Use reference normal image for comparison",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Use prompt ensemble (slower but more robust)",
    )

    args = parser.parse_args()

    # Initialize pipeline using factory function
    model_display = args.model if args.model else f"default {args.model_type}"
    print(f"Initializing {args.model_type} classification pipeline with {model_display}...")

    # Build kwargs for pipeline
    pipeline_kwargs = {
        "device": args.device,
        "temperature": args.temperature,
    }
    if args.model:
        pipeline_kwargs["model_name"] = args.model

    pipeline = get_classification_pipeline(args.model_type, **pipeline_kwargs)

    # Determine categories to process
    if args.category:
        categories = [args.category]
    else:
        categories = get_all_categories("visa")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Process each category
    for category in categories:
        print(f"\nProcessing category: {category}")

        # Get token mappings
        token_ids = get_token_ids_for_category("visa", category)
        if not token_ids:
            print(f"Warning: No token mappings found for {category}, skipping...")
            continue

        # Get defect descriptions
        defect_descriptions = get_defect_descriptions(category)

        # Process train and/or test sets
        modes = []
        if args.mode in ["train", "both"]:
            modes.append("train")
        if args.mode in ["test", "both"]:
            modes.append("test")

        for mode in modes:
            print(f"\nProcessing {mode} set for {category}...")

            # Get samples
            samples = get_visa_samples(args.visa_root, category, mode)
            if not samples:
                print(f"No samples found for {category}/{mode}")
                continue

            print(f"Found {len(samples)} samples")

            # Prepare output CSV
            output_file = os.path.join(args.output_dir, f"logits_visa_{category}_{mode}.csv")

            # Get reference image if requested
            reference_image = None
            if args.use_reference:
                ref_pattern = os.path.join(args.visa_root, category, "train", "good", "000.JPG")
                ref_candidates = glob.glob(ref_pattern)
                if not ref_candidates:
                    # Try any good image from train
                    ref_pattern = os.path.join(args.visa_root, category, "train", "good", "*.JPG")
                    ref_candidates = glob.glob(ref_pattern)
                if ref_candidates:
                    reference_image = ref_candidates[0]
                    print(f"Using reference image: {reference_image}")

            # Prepare CSV headers
            defect_keywords = [k for k in token_ids.keys()]
            scalar_features = ["MSP", "Energy", "Logit_gap"]
            headers = (
                ["ImagePath"]
                + [f"{k}_logit" for k in defect_keywords]
                + scalar_features
                + ["label"]
            )

            # Process samples
            results_data = []
            for sample in tqdm(samples, desc=f"Processing {category}/{mode}"):
                try:
                    if args.ensemble:
                        # Use prompt ensemble
                        formatted_variants = [
                            (sys_prompt, instr_template.format(defect_descriptions))
                            for sys_prompt, instr_template in PROMPT_VARIANTS
                        ]
                        result = pipeline.extract_with_prompt_variants(
                            image_path=sample["path"],
                            prompt_variants=formatted_variants,
                            reference_image_path=reference_image,
                            keyword_to_token_ids=token_ids,
                            category_name=category,
                        )
                    else:
                        # Single prompt
                        prompt = f"Analyze this image for anomaly detection. This {category} should be in perfect condition without any damage, flaw, defect, scratch, hole or broken part.\n\nPossible anomaly types:\n{defect_descriptions}\n\nCarefully examine the image and determine if it contains any anomalies."

                        result = pipeline.extract_logits_and_features(
                            image_path=sample["path"],
                            prompt=prompt,
                            reference_image_path=reference_image,
                            keyword_to_token_ids=token_ids,
                        )

                    # Prepare row data
                    row = [sample["path"]]

                    # Add logits
                    for keyword in defect_keywords:
                        row.append(result["logits"].get(keyword, float("nan")))

                    # Add scalar features
                    for feature in scalar_features:
                        row.append(result["features"].get(feature, float("nan")))

                    # Add label
                    row.append(sample["label"])

                    results_data.append(row)

                except Exception as e:
                    print(f"\nError processing {sample['path']}: {str(e)}")
                    # Add row with NaN values
                    row = (
                        [sample["path"]]
                        + [float("nan")] * (len(defect_keywords) + len(scalar_features))
                        + [sample["label"]]
                    )
                    results_data.append(row)

            # Write results to CSV
            with open(output_file, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(headers)
                writer.writerows(results_data)

            print(f"Results saved to: {output_file}")

    print("\nClassification complete!")


if __name__ == "__main__":
    main()
