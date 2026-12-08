#!/usr/bin/env python3
"""Core attention extraction module for Qwen3-VL anomaly detection.

Qwen3-VL differences from Qwen2.5-VL:
1. Patch size: 16x16 (vs 14x14)
2. Pixels per token: 32x32 (vs 28x28)
3. MRoPE layout: Interleaved [THWTHWTHW...] (vs chunked [TTT...HHH...WWW...])
4. Uses QK-norm in attention layers
5. DeepStack integration with multi-level ViT features
6. Must pop token_type_ids from inputs before forward pass
"""

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..base import BaseAttentionExtractor
from ...utils.spatial_entropy_utils import leibovici_entropy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Qwen3VLAttentionExtractor(BaseAttentionExtractor):
    """Extract and analyze attention from Qwen3-VL for anomaly detection.

    This extractor uses the Qwen3-VL model with eager attention implementation
    to extract attention weights during text generation.

    Key differences from Qwen2.5-VL:
    - Patch size: 16x16 (vs 14x14)
    - Pixels per token: 32x32 (vs 28x28)
    - Same token IDs as Qwen2.5-VL

    Attributes:
        VISION_START_TOKEN_ID: Token ID marking start of vision tokens (151652)
        IMAGE_PAD_TOKEN_ID: Token ID for image padding (151655)
        VISION_END_TOKEN_ID: Token ID marking end of vision tokens (151653)
    """

    # Qwen3-VL uses same token IDs as Qwen2.5-VL
    VISION_START_TOKEN_ID = 151652
    IMAGE_PAD_TOKEN_ID = 151655
    VISION_END_TOKEN_ID = 151653

    # Qwen3-VL specific constants
    _PATCH_SIZE = 16  # Different from Qwen2.5-VL (14)
    _MERGE_SIZE = 2

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-VL-4B-Instruct",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
    ):
        """Initialize the Qwen3-VL attention extractor.

        Args:
            model_name: Name of the Qwen3-VL model to use
            device: Device to run on ('cuda' or 'cpu')
            cache_dir: Directory for model cache
            sum_threshold: Minimum attention sum to consider
            entropy_threshold: Maximum entropy for focused attention
        """
        super().__init__(
            model_name=model_name,
            device=device,
            cache_dir=cache_dir,
            sum_threshold=sum_threshold,
            entropy_threshold=entropy_threshold,
        )
        self.setup_model()
        logger.info(f"Initialized {model_name} on {device}")

    def setup_model(self) -> None:
        """Load and configure the Qwen3-VL model and processor."""
        try:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError:
            raise ImportError(
                "Qwen3-VL requires transformers >= 4.45.0. "
                "Please upgrade: pip install --upgrade transformers"
            )

        self.processor = AutoProcessor.from_pretrained(self.model_name, cache_dir=self.cache_dir)

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.float16,
            device_map=self.device if self.device != "cpu" else None,
            attn_implementation="eager",  # Required for attention extraction
        )
        self.model.eval()

    def setup_attention_hooks(self) -> None:
        """Qwen3-VL uses output_attentions, so no hooks needed."""
        # Qwen3-VL supports output_attentions natively
        pass

    @property
    def patch_size(self) -> int:
        """Return the patch size in pixels (16 for Qwen3-VL)."""
        return self._PATCH_SIZE

    @property
    def merge_size(self) -> int:
        """Return the merge size (2 for Qwen3-VL)."""
        return self._MERGE_SIZE

    def _prepare_inputs(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Prepare inputs for Qwen3-VL, handling token_type_ids removal.

        Qwen3-VL requires removing token_type_ids from inputs before forward pass.

        Args:
            inputs: Raw inputs from processor

        Returns:
            Cleaned inputs ready for model
        """
        # Create a copy to avoid modifying original
        prepared = {k: v for k, v in inputs.items()}

        # IMPORTANT: Qwen3-VL requires removing token_type_ids
        prepared.pop("token_type_ids", None)

        return prepared

    def extract_attention(
        self, inputs: Dict[str, torch.Tensor], max_new_tokens: int = 256
    ) -> Dict[str, Any]:
        """Extract attention weights during generation.

        Args:
            inputs: Prepared model inputs (from processor)
            max_new_tokens: Maximum tokens to generate

        Returns:
            Dictionary containing:
                - attentions: List of attention tensors per generated token
                - generated_text: Generated text string
                - generated_tokens: List of token strings
                - generated_ids: List of token IDs
        """
        # Prepare inputs (remove token_type_ids for Qwen3-VL)
        prepared_inputs = self._prepare_inputs(inputs)

        all_attentions = []

        with torch.no_grad():
            # Generate with attention output
            outputs = self.model.generate(
                **prepared_inputs,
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
        input_length = inputs["input_ids"].shape[1]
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

    def get_image_token_info(self, input_ids: torch.Tensor) -> Tuple[int, int]:
        """Get image token range from input IDs.

        Args:
            input_ids: Input token IDs tensor

        Returns:
            Tuple of (start_index, end_index) for image tokens

        Raises:
            ValueError: If no vision tokens found in input
        """
        ids_list = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids

        try:
            image_start = ids_list.index(self.VISION_START_TOKEN_ID) + 1
            n_image_tokens = ids_list[image_start:].count(self.IMAGE_PAD_TOKEN_ID)
            return image_start, image_start + n_image_tokens
        except ValueError:
            raise ValueError("No vision tokens found in input")

    def analyze_token_attention(
        self,
        attentions: List[List[torch.Tensor]],
        token_idx: int,
        image_token_range: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        """Analyze attention from a specific token to image tokens.

        Args:
            attentions: Attention tensors from extract_attention
            token_idx: Index of the generated token to analyze
            image_token_range: Range of image tokens (start, end)

        Returns:
            List of layer results, each containing qualifying head analyses
        """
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
