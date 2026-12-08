#!/usr/bin/env python3
"""InternVL3 anomaly detection module.

This module provides attention extraction and classification pipelines
specifically for the InternVL3 vision-language model.

Key characteristics:
- Dynamic resolution with multiple tiles (1-12 tiles of 448x448)
- Uses forward hooks for attention extraction (no native output_attentions)
- Patch size: 14x14 pixels (before pixel unshuffle)
- Downsample ratio: 0.5 (pixel unshuffle)
- Tokens per tile: 256 (after pixel unshuffle)
- Effective pixels per token: 28x28
- Token IDs: <img> (151665), </img> (151666), <IMG_CONTEXT> (151667)
"""

from .attention_extractor import (
    IMG_CONTEXT_TOKEN_ID,
    IMG_END_TOKEN_ID,
    IMG_START_TOKEN_ID,
    InternVL3AttentionExtractor,
)
from .classification_pipeline import InternVL3ClassificationPipeline
from .pipeline import InternVL3AnomalyDetectionPipeline
from .token_mapper import (
    DOWNSAMPLE_RATIO,
    PATCH_SIZE,
    PIXELS_PER_TOKEN,
    TILE_SIZE,
    TOKEN_GRID_SIZE,
    TOKENS_PER_TILE,
    aggregate_attention_maps,
    build_token_boxes,
    build_token_boxes_dataclass,
    calculate_num_tiles,
    create_attention_mask,
    get_tile_attention_breakdown,
)

__all__ = [
    # Main classes
    "InternVL3AttentionExtractor",
    "InternVL3ClassificationPipeline",
    "InternVL3AnomalyDetectionPipeline",
    # Token IDs
    "IMG_START_TOKEN_ID",
    "IMG_END_TOKEN_ID",
    "IMG_CONTEXT_TOKEN_ID",
    # Token mapping functions
    "calculate_num_tiles",
    "build_token_boxes",
    "build_token_boxes_dataclass",
    "create_attention_mask",
    "aggregate_attention_maps",
    "get_tile_attention_breakdown",
    # Constants
    "TILE_SIZE",
    "PATCH_SIZE",
    "DOWNSAMPLE_RATIO",
    "TOKENS_PER_TILE",
    "TOKEN_GRID_SIZE",
    "PIXELS_PER_TOKEN",
]
