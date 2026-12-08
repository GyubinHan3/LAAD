#!/usr/bin/env python3
"""Evaluation script for VLMAD models.

Supports multiple model backends:
- qwen25vl: Qwen2.5-VL (default)
- qwen3vl: Qwen3-VL
- internvl3: InternVL3
"""

import argparse
import logging
import os
from pathlib import Path
import json
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from ..configs.config import get_config
from ..data.mvtec_dataset import MVTecEvaluator
from ..attention import get_pipeline, MODEL_REGISTRY
from ..evaluation.metrics import calculate_metrics
from ..visualization.results_viz import create_evaluation_report

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_single_image(
    detector,
    image_path: str,
    mask_path: Optional[str],
    prompts: List[str],
    output_dir: str,
) -> Dict:
    """Evaluate single image."""
    os.makedirs(output_dir, exist_ok=True)

    results = []

    # Load ground truth mask if available
    if mask_path and os.path.exists(mask_path):
        from PIL import Image

        gt_mask = np.array(Image.open(mask_path).convert("L"))
    else:
        gt_mask = None

    # Process with each prompt
    for prompt_idx, prompt in enumerate(prompts):
        logger.info(f"Processing with prompt {prompt_idx + 1}/{len(prompts)}")

        # Process image
        metadata = detector.process_image_for_anomaly(image_path, prompt)

        # Extract attention maps
        attention_map = detector.extract_attention_maps(metadata)

        # Generate segmentation mask
        if attention_map is not None:
            from PIL import Image

            image_size = Image.open(image_path).size[::-1]  # (H, W)
            pred_mask = detector.attention_to_segmentation_mask(attention_map, image_size)
        else:
            pred_mask = None

        # Calculate metrics if ground truth available
        if gt_mask is not None and pred_mask is not None:
            metrics = calculate_metrics(pred_mask, gt_mask)
            metrics_dict = metrics.__dict__
        else:
            metrics_dict = None

        # Save results
        result = {
            "prompt": prompt,
            "generated_text": metadata["generated_text"],
            "metrics": metrics_dict,
            "image_path": image_path,
            "mask_path": mask_path,
        }

        results.append(result)

    return results


def evaluate_category(
    detector,
    evaluator: MVTecEvaluator,
    category: str,
    prompts: List[str],
    output_dir: str,
    max_samples: Optional[int] = None,
) -> Dict:
    """Evaluate a single MVTec category."""
    category_output = os.path.join(output_dir, category)
    os.makedirs(category_output, exist_ok=True)

    # Get test samples
    samples = evaluator.get_test_samples(category)
    if max_samples:
        samples = samples[:max_samples]

    logger.info(f"Processing {len(samples)} samples for category: {category}")

    all_results = []
    defect_metrics = {}

    for idx, (image_path, mask_path, defect_type) in enumerate(tqdm(samples, desc=category)):
        sample_output = os.path.join(category_output, f"{defect_type}_{idx:04d}.json")

        try:
            # Process sample
            results = evaluate_single_image(
                detector,
                image_path,
                mask_path,
                prompts,
                os.path.dirname(sample_output),
            )

            # Save individual results
            with open(sample_output, "w") as f:
                json.dump(results, f, indent=2)

            # Aggregate metrics by defect type
            if defect_type not in defect_metrics:
                defect_metrics[defect_type] = []

            for result in results:
                if result["metrics"]:
                    defect_metrics[defect_type].append(result["metrics"])

            all_results.extend(results)

        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            continue

    # Calculate average metrics per defect type
    summary_metrics = {}
    for defect_type, metrics_list in defect_metrics.items():
        if metrics_list:
            avg_metrics = {}
            for key in metrics_list[0].keys():
                values = [m[key] for m in metrics_list if m[key] is not None]
                if values:
                    avg_metrics[key] = np.mean(values)
            summary_metrics[defect_type] = avg_metrics

    # Save category summary
    category_summary = {
        "category": category,
        "num_samples": len(samples),
        "defect_types": list(defect_metrics.keys()),
        "summary_metrics": summary_metrics,
    }

    with open(os.path.join(category_output, "summary.json"), "w") as f:
        json.dump(category_summary, f, indent=2)

    return category_summary


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate VLMAD models on MVTec dataset")

    # Configuration
    parser.add_argument("--config", help="Path to configuration file")

    # Model settings
    parser.add_argument("--model-name", help="Model name (overrides config)")
    parser.add_argument(
        "--model-type",
        choices=list(MODEL_REGISTRY.keys()),
        default="qwen25vl",
        help="Model type (qwen25vl, qwen3vl, internvl3)",
    )

    # Dataset settings
    parser.add_argument("--mvtec-root", help="MVTec dataset root (overrides config)")
    parser.add_argument("--categories", nargs="+", help="Categories to evaluate")
    parser.add_argument("--max-samples", type=int, help="Max samples per category")

    # Evaluation settings
    parser.add_argument("--single-image", help="Evaluate single image")
    parser.add_argument("--mask-path", help="Ground truth mask for single image")

    # Output settings
    parser.add_argument("--output-dir", default="./evaluation_results", help="Output directory")

    args = parser.parse_args()

    # Load configuration
    config = get_config(args.config)

    # Override config with command line arguments
    if args.model_name:
        config.model.name = args.model_name
    if args.mvtec_root:
        config.dataset.mvtec_root = args.mvtec_root

    # Initialize model
    logger.info(f"Initializing model: {config.model.name}")

    if args.model_type == "qwen" or config.model.type == "qwen":
        detector = Qwen25VLAnomalyDetector(
            model_name=config.model.name,
            attention_sum_threshold=config.attention.sum_threshold,
            entropy_threshold=config.attention.entropy_threshold,
            device=config.model.device,
        )
    else:
        raise NotImplementedError(f"Model type {args.model_type} not implemented")

    # Get prompts
    prompts = config.prompts

    # Single image evaluation
    if args.single_image:
        logger.info(f"Evaluating single image: {args.single_image}")
        results = evaluate_single_image(
            detector,
            args.single_image,
            args.mask_path,
            prompts,
            args.output_dir,
        )

        # Print results
        for result in results:
            print(f"\nPrompt: {result['prompt']}")
            print(f"Generated: {result['generated_text']}")
            if result["metrics"]:
                print("Metrics:")
                for k, v in result["metrics"].items():
                    print(f"  {k}: {v:.3f}")

    # MVTec evaluation
    else:
        evaluator = MVTecEvaluator(config.dataset.mvtec_root)

        # Select categories
        categories = args.categories or config.dataset.categories
        if not categories:
            categories = evaluator.categories

        logger.info(f"Evaluating categories: {categories}")

        # Process each category
        all_summaries = {}
        for category in categories:
            logger.info(f"\nProcessing category: {category}")

            try:
                summary = evaluate_category(
                    detector,
                    evaluator,
                    category,
                    prompts,
                    args.output_dir,
                    args.max_samples,
                )
                all_summaries[category] = summary
            except Exception as e:
                logger.error(f"Error processing category {category}: {e}")
                continue

        # Save overall summary
        with open(os.path.join(args.output_dir, "overall_summary.json"), "w") as f:
            json.dump(all_summaries, f, indent=2)

        # Generate report
        logger.info("Generating evaluation report...")
        create_evaluation_report(all_summaries, args.output_dir)

    logger.info(f"Evaluation complete. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
