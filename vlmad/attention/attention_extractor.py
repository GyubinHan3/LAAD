#!/usr/bin/env python3
"""Core attention extraction module for Qwen2.5-VL anomaly detection."""

import os
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from scipy.stats import entropy as scipy_entropy
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from ..utils.spatial_entropy_utils import leibovici_entropy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Qwen25VLAttentionExtractor:
    """Extract and analyze attention from Qwen2.5-VL for anomaly detection."""

    # Token IDs
    VISION_START_TOKEN_ID = 151652
    IMAGE_PAD_TOKEN_ID = 151655
    VISION_END_TOKEN_ID = 151653

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
    ):
        """Initialize the attention extractor."""
        self.model_name = model_name
        self.device = device
        # Use provided cache_dir, or HF_HUB_CACHE env var, or let HuggingFace use default
        # Expand ~ to user's home directory if present
        _cache = cache_dir or os.environ.get("HF_HUB_CACHE")
        self.cache_dir = os.path.expanduser(_cache) if _cache else None
        self.sum_threshold = sum_threshold
        self.entropy_threshold = entropy_threshold

        # Load model and processor
        self.processor = AutoProcessor.from_pretrained(model_name, cache_dir=self.cache_dir)

        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.float16,
            device_map=device if device != "cpu" else None,
            attn_implementation="eager",  # Required for attention extraction
        )
        self.model.eval()

        logger.info(f"Initialized {model_name} on {device}")

    def extract_attention(
        self, inputs: Dict[str, torch.Tensor], max_new_tokens: int = 128
    ) -> Dict[str, Any]:
        """Extract attention weights during generation."""
        all_attentions = []

        with torch.no_grad():
            # Generate with attention output
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                output_attentions=True,
                return_dict_in_generate=True,
            )

            # Extract attention for each generated token
            if hasattr(outputs, "attentions") and outputs.attentions is not None:
                for token_attentions in outputs.attentions:
                    token_layer_attentions = []
                    for layer_attn in token_attentions:
                        token_layer_attentions.append(layer_attn.cpu())
                    all_attentions.append(token_layer_attentions)

        # Extract generated tokens
        input_length = inputs.input_ids.shape[1]
        generated_ids = outputs.sequences[0][input_length:]
        generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)

        # Tokenize for analysis
        generated_tokens = []
        for token_id in generated_ids:
            token_text = self.processor.decode([token_id], skip_special_tokens=False)
            generated_tokens.append(token_text)

        return {
            "attentions": all_attentions,
            "generated_text": generated_text,
            "generated_tokens": generated_tokens,
            "generated_ids": generated_ids.tolist(),
        }

    def find_defect_tokens(self, generated_tokens: List[str]) -> Dict[str, List[int]]:
        """Find positions of defect-related tokens in generated text."""
        defect_keywords = [
            "crack",
            "defect",
            "damage",
            "bent",
            "anomaly",
            "irregular",
            "broken",
            "flaw",
            "scratch",
            "dent",
            "hole",
            "missing",
            "deform",
            "contamination",
            "misalign",
            "defective",
        ]

        token_positions = {}
        for idx, token in enumerate(generated_tokens):
            token_lower = token.lower()
            for keyword in defect_keywords:
                if keyword in token_lower:
                    if keyword not in token_positions:
                        token_positions[keyword] = []
                    token_positions[keyword].append(idx)

        return token_positions

    def analyze_token_attention(
        self,
        attentions: List[List[torch.Tensor]],
        token_idx: int,
        image_token_range: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        """Analyze attention from a specific token to image tokens."""
        if token_idx >= len(attentions):
            logger.error(f"Token index {token_idx} out of range")
            return []

        image_start, image_end = image_token_range
        token_attentions = attentions[token_idx]
        results = []

        for layer_idx, layer_attn in enumerate(token_attentions):
            if len(layer_attn.shape) == 4:
                # Extract attention from last position to image tokens
                attn_to_image = layer_attn[
                    0, :, -1, image_start:image_end
                ]  # [heads, n_image_tokens]

                layer_results = {"layer_idx": layer_idx, "heads": []}

                # Analyze each head
                for head_idx in range(attn_to_image.shape[0]):
                    head_attn = attn_to_image[head_idx].numpy()

                    # Calculate metrics
                    attn_sum = float(head_attn.sum())
                    attn_mean = float(head_attn.mean())
                    attn_max = float(head_attn.max())

                    # Calculate spatial entropy using Leibovici method
                    # Reshape 1D attention to 2D for spatial analysis
                    # Try to create a square-ish shape
                    n_tokens = len(head_attn)
                    h = int(np.sqrt(n_tokens))
                    w = n_tokens // h
                    if h * w < n_tokens:
                        h += 1

                    # Pad if necessary and reshape
                    padded_attn = np.pad(
                        head_attn,
                        (0, h * w - n_tokens),
                        mode="constant",
                        constant_values=0,
                    )
                    attn_2d = padded_attn.reshape(h, w)

                    # Calculate Leibovici entropy with appropriate threshold
                    # Use a threshold based on mean attention value
                    threshold = float(head_attn.mean() * 0.5) if head_attn.mean() > 0 else 0.01
                    entropy_result = leibovici_entropy(attn_2d, d=2.0, threshold=threshold)
                    attn_entropy = entropy_result.entropy

                    # Apply thresholds
                    if attn_sum >= self.sum_threshold and attn_entropy <= self.entropy_threshold:
                        layer_results["heads"].append(
                            {
                                "head_idx": head_idx,
                                "attention_map": head_attn,
                                "metrics": {
                                    "sum": attn_sum,
                                    "mean": attn_mean,
                                    "max": attn_max,
                                    "entropy": attn_entropy,
                                },
                            }
                        )

                if layer_results["heads"]:
                    results.append(layer_results)

        return results

    def get_image_token_info(self, input_ids: torch.Tensor) -> Tuple[int, int]:
        """Get image token range from input IDs."""
        ids_list = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids

        try:
            image_start = ids_list.index(self.VISION_START_TOKEN_ID) + 1
            n_image_tokens = ids_list[image_start:].count(self.IMAGE_PAD_TOKEN_ID)
            return image_start, image_start + n_image_tokens
        except ValueError:
            raise ValueError("No vision tokens found in input")
