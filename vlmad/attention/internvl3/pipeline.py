#!/usr/bin/env python3
"""Main pipeline for InternVL3 anomaly detection with attention analysis."""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from ..base import BaseAnomalyDetectionPipeline, ImageInfo, binarize_mask
from .attention_extractor import InternVL3AttentionExtractor
from .token_mapper import (
    PIXELS_PER_TOKEN,
    TILE_SIZE,
    TOKENS_PER_TILE,
    aggregate_attention_maps,
    build_token_boxes,
    calculate_num_tiles,
    create_attention_mask,
    get_tile_attention_breakdown,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InternVL3AnomalyDetectionPipeline(BaseAnomalyDetectionPipeline):
    """Complete pipeline for anomaly detection using InternVL3 with attention analysis.

    This pipeline combines hook-based attention extraction with multi-tile
    token-to-pixel mapping to generate segmentation masks for detected anomalies.

    Key characteristics:
    - Uses forward hooks for attention extraction (InternVL3 doesn't support output_attentions)
    - Dynamic resolution with multiple tiles (1-12 tiles of 448x448)
    - 256 tokens per tile after pixel unshuffle
    - 28x28 effective pixels per token
    """

    def __init__(
        self,
        model_name: str = "OpenGVLab/InternVL3_5-4B",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
        mask_threshold: float = 0.5,
        max_tiles: int = 12,
    ):
        """Initialize the pipeline.

        Args:
            model_name: Name of the InternVL3 model
            device: Device to run on
            cache_dir: Directory for model cache
            sum_threshold: Minimum attention sum threshold
            entropy_threshold: Maximum entropy threshold
            mask_threshold: Threshold for binary mask generation
            max_tiles: Maximum number of tiles for dynamic resolution
        """
        super().__init__(
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            sum_threshold=sum_threshold,
            entropy_threshold=entropy_threshold,
            mask_threshold=mask_threshold,
        )
        self.max_tiles = max_tiles
        self.setup_extractor()

    def setup_extractor(self) -> None:
        """Initialize the InternVL3 attention extractor."""
        self.extractor = InternVL3AttentionExtractor(
            model_name=self.model_name,
            device=self.device,
            cache_dir=self.cache_dir,
            sum_threshold=self.sum_threshold,
            entropy_threshold=self.entropy_threshold,
            max_tiles=self.max_tiles,
        )
        self.tokenizer = self.extractor.tokenizer
        self.model = self.extractor.model

    def build_token_mapping(
        self,
        image_width: int,
        image_height: int,
        num_tiles_w: int,
        num_tiles_h: int,
        seq_start: int,
    ) -> Tuple[List[Dict], int, int, int]:
        """Build token-to-pixel mapping for InternVL3 multi-tile images.

        Args:
            image_width: Original image width
            image_height: Original image height
            num_tiles_w: Number of tiles horizontally
            num_tiles_h: Number of tiles vertically
            seq_start: Starting sequence index for image tokens

        Returns:
            Tuple of (token_boxes, total_rows, total_cols, total_tokens)
        """
        return build_token_boxes(
            image_width,
            image_height,
            num_tiles_w,
            num_tiles_h,
            seq_start,
            use_thumbnail=True,
        )

    def process_image(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = 128,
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
        # Load image for size info
        image = Image.open(image_path).convert("RGB")
        original_size = image.size  # (width, height)

        # Calculate tile configuration
        num_tiles_w, num_tiles_h, total_tiles = calculate_num_tiles(
            original_size[0], original_size[1], max_tiles=self.max_tiles
        )

        # Extract attention
        logger.info("Extracting attention from InternVL3...")
        extraction_results = self.extractor.extract_attention(
            image_path=image_path,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
        )

        # Get image token info from a sample forward pass
        # For InternVL3, we estimate based on tile configuration
        n_image_tokens = total_tiles * TOKENS_PER_TILE
        image_start = 0  # Will be determined from actual tokenization
        image_end = n_image_tokens

        # Build token mapping
        token_boxes, tok_rows, tok_cols, _ = self.build_token_mapping(
            original_size[0],
            original_size[1],
            num_tiles_w,
            num_tiles_h,
            seq_start=image_start,
        )

        results = {
            "image_path": image_path,
            "prompt": prompt,
            "generated_text": extraction_results["generated_text"],
            "generated_tokens": extraction_results["generated_tokens"],
            "image_info": {
                "original_size": original_size,
                "resized_size": (num_tiles_w * TILE_SIZE, num_tiles_h * TILE_SIZE),
                "n_image_tokens": n_image_tokens,
                "image_token_range": (image_start, image_end),
                "token_grid": (tok_rows, tok_cols),
                "pixels_per_token": PIXELS_PER_TOKEN,
            },
            "tile_info": extraction_results["tile_info"],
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

                        # Aggregate and create mask
                        aggregated_attention = aggregate_attention_maps(
                            token_analysis,
                            token_boxes,
                            num_tiles_w,
                            num_tiles_h,
                            use_thumbnail=True,
                            aggregation="weighted_mean",
                        )

                        # Create soft segmentation mask
                        soft_mask = create_attention_mask(
                            aggregated_attention,
                            token_boxes,
                            original_size,
                            normalize=True,
                            aggregation="max",
                        )

                        # Store both soft and binary masks
                        mask_key = f"{keyword}_pos{pos}"
                        segmentation_masks[mask_key] = {
                            "soft": soft_mask,
                            "binary": binarize_mask(soft_mask, self.mask_threshold),
                        }

                        # Also get per-tile breakdown for analysis
                        tile_breakdown = get_tile_attention_breakdown(
                            aggregated_attention,
                            num_tiles_w,
                            num_tiles_h,
                            use_thumbnail=True,
                        )
                        results[f"tile_attention_{mask_key}"] = tile_breakdown

                attention_analyses[keyword] = keyword_analyses

            results["attention_analyses"] = attention_analyses
            results["segmentation_masks"] = segmentation_masks
            results["attentions"] = extraction_results["attentions"]

        return results

    def save_results(
        self, results: Dict[str, Any], output_dir: str, save_attention: bool = True
    ) -> None:
        """Save pipeline results to disk.

        Args:
            results: Results from process_image
            output_dir: Directory to save results
            save_attention: Whether to save raw attention tensors
        """
        os.makedirs(output_dir, exist_ok=True)

        # Prepare serializable metadata
        metadata = {}
        for key, value in results.items():
            # Skip non-serializable items
            if key in ["attentions", "segmentation_masks", "token_mapping", "attention_analyses"]:
                continue
            if key.startswith("tile_attention_"):
                continue

            # Handle numpy arrays and tensors
            if isinstance(value, np.ndarray):
                metadata[key] = value.tolist()
            elif isinstance(value, torch.Tensor):
                metadata[key] = value.tolist()
            elif isinstance(value, dict):
                # Recursively handle dicts
                serializable_dict = {}
                for k, v in value.items():
                    if isinstance(v, (np.ndarray, torch.Tensor)):
                        serializable_dict[k] = v.tolist() if hasattr(v, "tolist") else str(v)
                    else:
                        serializable_dict[k] = v
                metadata[key] = serializable_dict
            else:
                metadata[key] = value

        # Add summary info
        if "token_mapping" in results:
            metadata["token_mapping_info"] = {
                "n_tokens": len(results["token_mapping"]),
            }

        if "segmentation_masks" in results:
            metadata["segmentation_masks_info"] = list(results["segmentation_masks"].keys())

        # Save metadata
        with open(os.path.join(output_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        # Save attention tensors
        if save_attention and "attentions" in results:
            torch.save(results["attentions"], os.path.join(output_dir, "attentions.pt"))

        # Save full attention analysis
        if "attention_analyses" in results:
            import pickle

            with open(os.path.join(output_dir, "attention_analyses.pkl"), "wb") as f:
                pickle.dump(results["attention_analyses"], f)

        # Save segmentation masks
        if "segmentation_masks" in results:
            for mask_name, mask in results["segmentation_masks"].items():
                mask_path = os.path.join(output_dir, f"mask_{mask_name}.npy")
                np.save(mask_path, mask)

        # Save tile attention breakdowns
        for key, value in results.items():
            if key.startswith("tile_attention_"):
                tile_path = os.path.join(output_dir, f"{key}.pkl")
                import pickle

                with open(tile_path, "wb") as f:
                    pickle.dump(value, f)

        logger.info(f"Results saved to {output_dir}")

    def batch_process(
        self,
        image_paths: List[str],
        prompts: List[str],
        output_base_dir: str,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Process multiple images in batch.

        Args:
            image_paths: List of image paths
            prompts: List of prompts (one per image)
            output_base_dir: Base directory for saving results
            **kwargs: Additional arguments for process_image

        Returns:
            List of result dictionaries
        """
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
