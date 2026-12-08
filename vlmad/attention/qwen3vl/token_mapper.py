#!/usr/bin/env python3
"""Token-to-pixel mapping utilities for Qwen3-VL.

Qwen3-VL specifics:
- Patch size: 16x16 pixels (different from Qwen2.5-VL's 14x14)
- Merge size: 2x2 patches
- Pixels per token: 32x32 (different from Qwen2.5-VL's 28x28)
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.ndimage import zoom

from ..base import TokenBox

# Qwen3-VL specific constants
PATCH_SIZE = 16  # Qwen3-VL uses 16x16 patches (vs 14x14 in Qwen2.5-VL)
MERGE_SIZE = 2
PIXELS_PER_TOKEN = PATCH_SIZE * MERGE_SIZE  # 32 (vs 28 in Qwen2.5-VL)


def build_token_boxes(
    grid_thw: torch.Tensor,
    seq_start: int,
    patch_size: int = PATCH_SIZE,
    merge_size: int = MERGE_SIZE,
) -> Tuple[List[Dict], int, int]:
    """
    Build token-to-pixel mapping for Qwen3-VL.

    Args:
        grid_thw: Tensor with (time, height, width) dimensions for patches
        seq_start: Starting position in sequence
        patch_size: Size of each patch in pixels (default: 16 for Qwen3-VL)
        merge_size: Number of patches merged into one token (default: 2)

    Returns:
        token_boxes: List of dicts with token position and pixel coordinates
        tok_rows: Number of token rows
        tok_cols: Number of token columns
    """
    _, n_patch_h, n_patch_w = grid_thw.tolist()
    tok_rows = math.ceil(n_patch_h / merge_size)
    tok_cols = math.ceil(n_patch_w / merge_size)

    boxes = []
    for k in range(tok_rows * tok_cols):
        r, c = divmod(k, tok_cols)

        y0 = r * merge_size * patch_size
        x0 = c * merge_size * patch_size
        y1 = min(y0 + merge_size * patch_size, n_patch_h * patch_size)
        x1 = min(x0 + merge_size * patch_size, n_patch_w * patch_size)

        boxes.append(
            {
                "seq_idx": seq_start + k,
                "row": r,
                "col": c,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            }
        )

    return boxes, tok_rows, tok_cols


def build_token_boxes_dataclass(
    grid_thw: torch.Tensor,
    seq_start: int,
    patch_size: int = PATCH_SIZE,
    merge_size: int = MERGE_SIZE,
) -> Tuple[List[TokenBox], int, int]:
    """
    Build token-to-pixel mapping returning TokenBox dataclass instances.

    Args:
        grid_thw: Tensor with (time, height, width) dimensions for patches
        seq_start: Starting position in sequence
        patch_size: Size of each patch in pixels (default: 16 for Qwen3-VL)
        merge_size: Number of patches merged into one token (default: 2)

    Returns:
        token_boxes: List of TokenBox instances
        tok_rows: Number of token rows
        tok_cols: Number of token columns
    """
    _, n_patch_h, n_patch_w = grid_thw.tolist()
    tok_rows = math.ceil(n_patch_h / merge_size)
    tok_cols = math.ceil(n_patch_w / merge_size)

    boxes = []
    for k in range(tok_rows * tok_cols):
        r, c = divmod(k, tok_cols)

        y0 = r * merge_size * patch_size
        x0 = c * merge_size * patch_size
        y1 = min(y0 + merge_size * patch_size, n_patch_h * patch_size)
        x1 = min(x0 + merge_size * patch_size, n_patch_w * patch_size)

        boxes.append(
            TokenBox(
                seq_idx=seq_start + k,
                row=r,
                col=c,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
            )
        )

    return boxes, tok_rows, tok_cols


def create_attention_mask(
    attention_weights: np.ndarray,
    token_boxes: List[Dict],
    image_size: Tuple[int, int],
    resized_size: Tuple[int, int],
    normalize: bool = True,
) -> np.ndarray:
    """
    Create soft segmentation mask from attention weights.

    This function returns a continuous (soft) mask in [0, 1] range, preserving
    the attention magnitude information. Use `binarize_mask` from base.py
    to convert to binary mask when needed.

    Args:
        attention_weights: Attention weights for image tokens
        token_boxes: Token-to-pixel mapping
        image_size: Original image size (width, height)
        resized_size: Resized image size (width, height)
        normalize: If True, normalize mask to [0, 1] range (default: True)

    Returns:
        Soft segmentation mask at original image size with values in [0, 1]
    """
    # Create mask at resized resolution
    mask = np.zeros((resized_size[1], resized_size[0]), dtype=np.float32)

    # Fill mask using token boxes
    for i, box in enumerate(token_boxes):
        if i < len(attention_weights):
            score = attention_weights[i]
            x0, y0, x1, y1 = box["x0"], box["y0"], box["x1"], box["y1"]
            mask[y0:y1, x0:x1] = score

    # Resize to original image size
    scale_y = image_size[1] / resized_size[1]
    scale_x = image_size[0] / resized_size[0]
    mask_original = zoom(mask, (scale_y, scale_x), order=1)

    # Normalize to [0, 1] range
    if normalize and mask_original.max() > 0:
        mask_original = mask_original / mask_original.max()

    return mask_original.astype(np.float32)


def aggregate_attention_maps(
    attention_results: List[Dict],
    token_boxes: List[Dict],
    grid_shape: Tuple[int, int],
    aggregation: str = "mean",
) -> np.ndarray:
    """
    Aggregate attention maps from multiple heads/layers.

    Args:
        attention_results: List of attention analysis results
        token_boxes: Token-to-pixel mapping
        grid_shape: Shape of token grid (rows, cols)
        aggregation: Method to aggregate ('mean', 'max', 'weighted_mean')

    Returns:
        Aggregated attention map
    """
    all_maps = []
    weights = []

    for layer_data in attention_results:
        for head_data in layer_data["heads"]:
            attn_map = head_data["attention_map"]
            metrics = head_data["metrics"]

            # Reshape to grid if needed
            if len(attn_map) == grid_shape[0] * grid_shape[1]:
                attn_grid = attn_map.reshape(grid_shape)
                all_maps.append(attn_grid)

                # Weight by inverse entropy (more focused = higher weight)
                if aggregation == "weighted_mean":
                    weight = 1.0 / (metrics["entropy"] + 1e-6)
                    weights.append(weight)

    if not all_maps:
        return np.zeros(grid_shape)

    all_maps = np.stack(all_maps)

    if aggregation == "mean":
        return np.mean(all_maps, axis=0)
    elif aggregation == "max":
        return np.max(all_maps, axis=0)
    elif aggregation == "weighted_mean":
        weights = np.array(weights)
        weights = weights / weights.sum()
        return np.average(all_maps, axis=0, weights=weights)
    else:
        raise ValueError(f"Unknown aggregation method: {aggregation}")
