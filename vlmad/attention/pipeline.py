#!/usr/bin/env python3
"""Main pipeline for Qwen2.5-VL anomaly detection with attention analysis."""

import os
import torch
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional, Any
import logging
import json

from .attention_extractor import Qwen25VLAttentionExtractor
from .base import binarize_mask
from .token_mapper import (
    build_token_boxes,
    create_attention_mask,
    aggregate_attention_maps,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Qwen25VLAnomalyDetectionPipeline:
    """Complete pipeline for anomaly detection using Qwen2.5-VL with attention analysis."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
        mask_threshold: float = 0.5,
    ):
        """Initialize the pipeline."""
        self.device = device
        self.mask_threshold = mask_threshold

        # Initialize attention extractor
        self.extractor = Qwen25VLAttentionExtractor(
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            sum_threshold=sum_threshold,
            entropy_threshold=entropy_threshold,
        )

        self.processor = self.extractor.processor
        self.model = self.extractor.model

    def process_image(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = 256,
        analyze_attention: bool = True,
    ) -> Dict[str, Any]:
        """
        Process an image for anomaly detection with attention analysis.

        Args:
            image_path: Path to input image
            prompt: Text prompt for the model
            max_new_tokens: Maximum tokens to generate
            analyze_attention: Whether to analyze attention patterns

        Returns:
            Dictionary with results including generated text, attention analysis, and masks
        """
        # Load image
        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        # Prepare inputs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.processor(text=[text], images=[image], return_tensors="pt")

        if self.device != "cpu":
            inputs = inputs.to(self.device)

        # Get image token information
        input_ids = inputs.input_ids[0]
        image_start, image_end = self.extractor.get_image_token_info(input_ids)

        # Get token mapping
        grid_thw = inputs.image_grid_thw[0]
        token_boxes, tok_rows, tok_cols = build_token_boxes(
            grid_thw,
            seq_start=image_start,
            patch_size=self.processor.image_processor.patch_size,
            merge_size=self.processor.image_processor.merge_size,
        )

        # Calculate resized dimensions
        H_px = grid_thw[1].item() * self.processor.image_processor.patch_size
        W_px = grid_thw[2].item() * self.processor.image_processor.patch_size

        # Extract attention
        logger.info("Generating text and extracting attention...")
        extraction_results = self.extractor.extract_attention(inputs, max_new_tokens)

        results = {
            "image_path": image_path,
            "prompt": prompt,
            "generated_text": extraction_results["generated_text"],
            "generated_tokens": extraction_results["generated_tokens"],
            "image_info": {
                "original_size": original_size,
                "resized_size": (W_px, H_px),
                "n_image_tokens": image_end - image_start,
                "image_token_range": (image_start, image_end),
                "token_grid": (tok_rows, tok_cols),
            },
            "token_mapping": token_boxes,
        }

        if analyze_attention:
            # Find defect tokens
            defect_positions = self.extractor.find_defect_tokens(
                extraction_results["generated_tokens"]
            )
            results["defect_token_positions"] = defect_positions

            # Analyze attention for defect tokens
            attention_analyses = {}
            segmentation_masks = {}

            for keyword, positions in defect_positions.items():
                keyword_analyses = []

                for pos in positions:
                    # Analyze attention for this token
                    token_analysis = self.extractor.analyze_token_attention(
                        extraction_results["attentions"],
                        token_idx=pos,
                        image_token_range=(image_start, image_end),
                    )

                    if token_analysis:
                        keyword_analyses.append(
                            {
                                "token_position": pos,
                                "token_text": extraction_results["generated_tokens"][pos],
                                "attention_analysis": token_analysis,
                            }
                        )

                        # Create segmentation mask
                        aggregated_attention = aggregate_attention_maps(
                            token_analysis,
                            token_boxes,
                            (tok_rows, tok_cols),
                            aggregation="weighted_mean",
                        )

                        # Flatten and create soft mask
                        flat_attention = aggregated_attention.flatten()
                        soft_mask = create_attention_mask(
                            flat_attention,
                            token_boxes,
                            original_size,
                            (W_px, H_px),
                            normalize=True,
                        )

                        # Store both soft and binary masks
                        mask_key = f"{keyword}_pos{pos}"
                        segmentation_masks[mask_key] = {
                            "soft": soft_mask,
                            "binary": binarize_mask(soft_mask, self.mask_threshold),
                        }

                attention_analyses[keyword] = keyword_analyses

            results["attention_analyses"] = attention_analyses
            results["segmentation_masks"] = segmentation_masks
            results["attentions"] = extraction_results["attentions"]  # Store raw attention

        return results

    def save_results(self, results: Dict[str, Any], output_dir: str, save_attention: bool = True):
        """Save pipeline results to disk."""
        os.makedirs(output_dir, exist_ok=True)

        # Save metadata (without large tensors and numpy arrays)
        metadata = {
            k: v
            for k, v in results.items()
            if k
            not in [
                "attentions",
                "segmentation_masks",
                "token_mapping",
                "attention_analyses",
            ]
        }

        # Add summary info
        metadata["token_mapping_info"] = {
            "n_tokens": len(results.get("token_mapping", [])),
            "grid_shape": results["image_info"]["token_grid"],
        }

        if "segmentation_masks" in results:
            metadata["segmentation_masks_info"] = list(results["segmentation_masks"].keys())

        # Add attention analysis summary (without numpy arrays)
        if "attention_analyses" in results:
            attention_summary = {}
            for keyword, analyses in results["attention_analyses"].items():
                keyword_summary = []
                for analysis in analyses:
                    analysis_summary = {
                        "token_position": analysis["token_position"],
                        "token_text": analysis["token_text"],
                        "n_significant_layers": len(analysis["attention_analysis"]),
                        "layer_summaries": [],
                    }

                    # Add layer summaries without numpy arrays
                    for layer_data in analysis["attention_analysis"]:
                        layer_summary = {
                            "layer_idx": layer_data["layer_idx"],
                            "n_heads": len(layer_data["heads"]),
                            "head_metrics": [],
                        }

                        for head_data in layer_data["heads"]:
                            layer_summary["head_metrics"].append(
                                {
                                    "head_idx": head_data["head_idx"],
                                    "metrics": head_data["metrics"],  # These are already floats
                                }
                            )

                        analysis_summary["layer_summaries"].append(layer_summary)

                    keyword_summary.append(analysis_summary)

                attention_summary[keyword] = keyword_summary

            metadata["attention_analysis_summary"] = attention_summary

        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        # Save attention tensors
        if save_attention and "attentions" in results:
            torch.save(results["attentions"], os.path.join(output_dir, "attentions.pt"))

        # Save full attention analysis with numpy arrays
        if "attention_analyses" in results:
            import pickle

            with open(os.path.join(output_dir, "attention_analyses.pkl"), "wb") as f:
                pickle.dump(results["attention_analyses"], f)

        # Save segmentation masks
        if "segmentation_masks" in results:
            for mask_name, mask in results["segmentation_masks"].items():
                mask_path = os.path.join(output_dir, f"mask_{mask_name}.npy")
                np.save(mask_path, mask)

        logger.info(f"Results saved to {output_dir}")

    def batch_process(
        self, image_paths: List[str], prompts: List[str], output_base_dir: str, **kwargs
    ) -> List[Dict[str, Any]]:
        """Process multiple images in batch."""
        all_results = []

        for idx, (image_path, prompt) in enumerate(zip(image_paths, prompts)):
            logger.info(f"Processing {idx + 1}/{len(image_paths)}: {os.path.basename(image_path)}")

            try:
                results = self.process_image(image_path, prompt, **kwargs)

                # Save individual results
                output_dir = os.path.join(output_base_dir, f"sample_{idx:04d}")
                self.save_results(results, output_dir)

                all_results.append(results)

            except Exception as e:
                logger.error(f"Error processing {image_path}: {str(e)}")
                all_results.append({"image_path": image_path, "error": str(e)})

        return all_results
