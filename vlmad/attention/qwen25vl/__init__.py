#!/usr/bin/env python3
"""Qwen2.5-VL anomaly detection module.

This module provides attention extraction and classification pipelines
specifically for the Qwen2.5-VL vision-language model.

Key characteristics:
- Patch size: 14x14 pixels
- Merge size: 2x2 patches
- Pixels per token: 28x28
- Token IDs: 151652 (vision_start), 151653 (vision_end), 151655 (image_pad)
"""

from .attention_extractor import Qwen25VLAttentionExtractor
from .classification_pipeline import Qwen25VLClassificationPipeline
from .pipeline import Qwen25VLAnomalyDetectionPipeline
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
VISION_START_TOKEN_ID = Qwen25VLAttentionExtractor.VISION_START_TOKEN_ID
VISION_END_TOKEN_ID = Qwen25VLAttentionExtractor.VISION_END_TOKEN_ID
IMAGE_PAD_TOKEN_ID = Qwen25VLAttentionExtractor.IMAGE_PAD_TOKEN_ID

__all__ = [
    # Main classes
    "Qwen25VLAttentionExtractor",
    "Qwen25VLClassificationPipeline",
    "Qwen25VLAnomalyDetectionPipeline",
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
