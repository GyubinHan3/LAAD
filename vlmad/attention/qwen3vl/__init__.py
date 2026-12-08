#!/usr/bin/env python3
"""Qwen3-VL anomaly detection module.

This module provides attention extraction and classification pipelines
specifically for the Qwen3-VL vision-language model.

Key characteristics (different from Qwen2.5-VL):
- Patch size: 16x16 pixels (vs 14x14)
- Merge size: 2x2 patches
- Pixels per token: 32x32 (vs 28x28)
- Token IDs: Same as Qwen2.5-VL (151652/151653/151655)
- MRoPE Layout: Interleaved (vs chunked in Qwen2.5-VL)
- Requires removing token_type_ids from inputs
"""

from .attention_extractor import Qwen3VLAttentionExtractor
from .classification_pipeline import Qwen3VLClassificationPipeline
from .pipeline import Qwen3VLAnomalyDetectionPipeline
from .token_mapper import (
    MERGE_SIZE,
    PATCH_SIZE,
    PIXELS_PER_TOKEN,
    aggregate_attention_maps,
    build_token_boxes,
    build_token_boxes_dataclass,
    create_attention_mask,
)

# Re-export token IDs from extractor for consistency with InternVL3
VISION_START_TOKEN_ID = Qwen3VLAttentionExtractor.VISION_START_TOKEN_ID
VISION_END_TOKEN_ID = Qwen3VLAttentionExtractor.VISION_END_TOKEN_ID
IMAGE_PAD_TOKEN_ID = Qwen3VLAttentionExtractor.IMAGE_PAD_TOKEN_ID

__all__ = [
    # Main classes
    "Qwen3VLAttentionExtractor",
    "Qwen3VLClassificationPipeline",
    "Qwen3VLAnomalyDetectionPipeline",
    # Token mapping functions
    "build_token_boxes",
    "build_token_boxes_dataclass",
    "create_attention_mask",
    "aggregate_attention_maps",
    # Constants
    "PATCH_SIZE",
    "MERGE_SIZE",
    "PIXELS_PER_TOKEN",
    # Token IDs
    "VISION_START_TOKEN_ID",
    "VISION_END_TOKEN_ID",
    "IMAGE_PAD_TOKEN_ID",
]
