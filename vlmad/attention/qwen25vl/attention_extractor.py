#!/usr/bin/env python3
"""Core attention extraction module for Qwen2.5-VL anomaly detection."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ..base import BaseAttentionExtractor
from ...utils.spatial_entropy_utils import leibovici_entropy

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Qwen25VLAttentionExtractor(BaseAttentionExtractor):
    """Extract and analyze attention from Qwen2.5-VL for anomaly detection.

    This extractor uses a memory-efficient single-model approach:
    1. Generate text with SDPA attention (correct output)
    2. Extract attention via hooks that compute Q*K^T manually during forward pass

    This avoids loading two models (which would double memory usage).

    Attributes:
        VISION_START_TOKEN_ID: Token ID marking start of vision tokens (151652)
        IMAGE_PAD_TOKEN_ID: Token ID for image padding (151655)
        VISION_END_TOKEN_ID: Token ID marking end of vision tokens (151653)
    """

    # Qwen2.5-VL specific token IDs
    VISION_START_TOKEN_ID = 151652
    IMAGE_PAD_TOKEN_ID = 151655
    VISION_END_TOKEN_ID = 151653

    # Qwen2.5-VL specific constants
    _PATCH_SIZE = 14
    _MERGE_SIZE = 2

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
    ):
        """Initialize the Qwen2.5-VL attention extractor.

        Args:
            model_name: Name of the Qwen2.5-VL model to use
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
        """Load and configure the Qwen2.5-VL model and processor.

        Loads a single model with SDPA attention for memory efficiency.
        Attention extraction is done via hooks that compute Q*K^T manually.
        """
        self.processor = AutoProcessor.from_pretrained(self.model_name, cache_dir=self.cache_dir)

        # Load single model with SDPA (memory efficient, correct generation)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name,
            cache_dir=self.cache_dir,
            torch_dtype=torch.float16,
            device_map=self.device if self.device != "cpu" else None,
            attn_implementation="sdpa",
        )
        self.model.eval()

    def setup_attention_hooks(self) -> None:
        """Qwen2.5-VL uses hook-based attention extraction."""
        pass

    @property
    def patch_size(self) -> int:
        """Return the patch size in pixels (14 for Qwen2.5-VL)."""
        return self._PATCH_SIZE

    @property
    def merge_size(self) -> int:
        """Return the merge size (2 for Qwen2.5-VL)."""
        return self._MERGE_SIZE

    def extract_attention(
        self, inputs: Dict[str, torch.Tensor], max_new_tokens: int = 128
    ) -> Dict[str, Any]:
        """Extract attention weights using memory-efficient approach.

        1. Generate text using SDPA model with standard generate()
        2. Run a single forward pass with hooks to compute attention from Q*K^T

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
        with torch.no_grad():
            # Step 1: Generate text with SDPA model (correct generation)
            gen_outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

            # Extract generated tokens
            input_length = inputs["input_ids"].shape[1]
            generated_ids = gen_outputs[0][input_length:]
            generated_text = self.processor.decode(generated_ids, skip_special_tokens=True)

            # Tokenize for analysis
            generated_tokens = []
            for token_id in generated_ids:
                token_text = self.processor.decode([token_id], skip_special_tokens=False)
                generated_tokens.append(token_text)

            # Step 2: Extract attention via hooks
            all_attentions = self._extract_attention_via_hooks(inputs, gen_outputs[0], input_length)

        return {
            "attentions": all_attentions,
            "generated_text": generated_text,
            "generated_tokens": generated_tokens,
            "generated_ids": generated_ids.tolist(),
        }

    def _extract_attention_via_hooks(
        self,
        inputs: Dict[str, torch.Tensor],
        full_sequence: torch.Tensor,
        input_length: int,
    ) -> List[List[torch.Tensor]]:
        """Extract attention weights by computing Q*K^T manually via hooks.

        This works with SDPA models by hooking into the attention layers
        and computing attention weights from the Q and K projections.

        Args:
            inputs: Original model inputs
            full_sequence: Full sequence including generated tokens
            input_length: Length of input (before generation)

        Returns:
            List of attention tensors per generated token
        """
        full_seq_len = full_sequence.shape[0]
        n_generated = full_seq_len - input_length

        if n_generated <= 0:
            return []

        # Storage for attention weights from each layer
        layer_attentions = {}
        hooks = []

        def make_attention_hook(layer_idx):
            """Create a hook that computes attention weights from Q and K."""

            def hook(module, args, kwargs, output):
                # In Qwen2.5-VL, self_attn may receive kwargs
                # Try to get hidden_states from args or kwargs
                if args:
                    hidden_states = args[0]
                elif "hidden_states" in kwargs:
                    hidden_states = kwargs["hidden_states"]
                else:
                    return  # Cannot extract attention

                bsz, q_len, hidden_size = hidden_states.size()

                # Get Q, K projections
                q = module.q_proj(hidden_states)
                k = module.k_proj(hidden_states)

                # Get dimensions
                num_heads = module.num_heads
                head_dim = module.head_dim

                # Handle GQA (grouped query attention) if present
                num_key_value_heads = getattr(module, "num_key_value_heads", num_heads)
                num_key_value_groups = num_heads // num_key_value_heads

                # Reshape Q: [bsz, q_len, num_heads * head_dim] -> [bsz, num_heads, q_len, head_dim]
                q = q.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)

                # Reshape K: [bsz, q_len, num_kv_heads * head_dim] -> [bsz, num_kv_heads, q_len, head_dim]
                k = k.view(bsz, q_len, num_key_value_heads, head_dim).transpose(1, 2)

                # Expand K for GQA if needed
                if num_key_value_groups > 1:
                    k = k.repeat_interleave(num_key_value_groups, dim=1)

                # Compute attention weights: softmax(Q @ K^T / sqrt(d_k))
                scale = head_dim**-0.5
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale

                # Apply causal mask
                causal_mask = torch.triu(
                    torch.ones(q_len, q_len, device=attn_weights.device, dtype=torch.bool),
                    diagonal=1,
                )
                attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))

                # Softmax
                attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32)

                # Store attention weights
                layer_attentions[layer_idx] = attn_weights.detach().cpu()

            return hook

        # Register hooks on all attention layers
        # Qwen2.5-VL structure: model.model.language_model.layers
        language_model = self.model.model.language_model
        for idx, layer in enumerate(language_model.layers):
            hook = layer.self_attn.register_forward_hook(make_attention_hook(idx), with_kwargs=True)
            hooks.append(hook)

        try:
            # Prepare forward inputs
            forward_inputs = {
                "input_ids": full_sequence.unsqueeze(0),
                "return_dict": True,
                "use_cache": False,
            }

            # Copy image inputs
            for key in ["pixel_values", "image_grid_thw"]:
                if key in inputs:
                    forward_inputs[key] = inputs[key]

            # Extend attention mask
            if "attention_mask" in inputs:
                orig_mask = inputs["attention_mask"]
                n_extend = full_seq_len - orig_mask.shape[1]
                extended_mask = torch.ones(
                    (orig_mask.shape[0], n_extend),
                    dtype=orig_mask.dtype,
                    device=orig_mask.device,
                )
                forward_inputs["attention_mask"] = torch.cat([orig_mask, extended_mask], dim=1)

            # Run forward pass to trigger hooks
            with torch.no_grad():
                _ = self.model(**forward_inputs)

        finally:
            # Remove hooks
            for hook in hooks:
                hook.remove()

        # Organize attention by generated token
        all_attentions = []
        for gen_idx in range(n_generated):
            token_pos = input_length + gen_idx
            token_layer_attentions = []

            for layer_idx in sorted(layer_attentions.keys()):
                layer_attn = layer_attentions[layer_idx]
                # Extract attention FROM token_pos TO all previous tokens
                # Shape: [batch, heads, seq_len, seq_len] -> [batch, heads, 1, token_pos+1]
                token_attn = layer_attn[:, :, token_pos : token_pos + 1, : token_pos + 1]
                token_layer_attentions.append(token_attn)

            all_attentions.append(token_layer_attentions)

        return all_attentions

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

                    # Calculate Leibovici entropy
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
