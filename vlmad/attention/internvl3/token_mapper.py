#!/usr/bin/env python3
"""Token-to-pixel mapping utilities for InternVL3.

InternVL3 specifics:
- Uses dynamic resolution with multiple tiles (1-12 tiles)
- Each tile is 448x448 pixels
- Patch size: 14x14 pixels
- Downsample ratio: 0.5 (pixel unshuffle)
- Tokens per tile: 256 (after pixel unshuffle)
- Effective pixels per token: 28x28 (448/16 = 28)
"""

import math
from typing import Dict, List, Tuple

import numpy as np

from ..base import TokenBox

# InternVL3 specific constants
TILE_SIZE = 448  # Each tile is 448x448 pixels
PATCH_SIZE = 14  # ViT patch size
DOWNSAMPLE_RATIO = 0.5  # Pixel unshuffle ratio

# After pixel unshuffle: (448/14)^2 * 0.5^2 = 32^2 * 0.25 = 256 tokens per tile
TOKENS_PER_TILE = int((TILE_SIZE // PATCH_SIZE) ** 2 * (DOWNSAMPLE_RATIO**2))  # 256

# Token grid per tile: sqrt(256) = 16
TOKEN_GRID_SIZE = int(math.sqrt(TOKENS_PER_TILE))  # 16

# Effective pixels per token: 448 / 16 = 28
PIXELS_PER_TOKEN = TILE_SIZE // TOKEN_GRID_SIZE  # 28


def calculate_num_tiles(
    image_width: int,
    image_height: int,
    min_tiles: int = 1,
    max_tiles: int = 12,
    use_thumbnail: bool = True,
) -> Tuple[int, int, int]:
    """
    Calculate optimal tile configuration for an image.

    InternVL3 uses dynamic resolution where images are divided into tiles
    based on both image resolution and aspect ratio. The algorithm:
    1. Calculates minimum tiles needed to avoid excessive downscaling
    2. Finds configurations that match the aspect ratio
    3. Prefers configurations that preserve image detail

    Args:
        image_width: Original image width
        image_height: Original image height
        min_tiles: Minimum number of tiles
        max_tiles: Maximum number of tiles
        use_thumbnail: Whether to add a thumbnail tile

    Returns:
        Tuple of (num_tiles_w, num_tiles_h, total_tiles)
    """
    aspect_ratio = image_width / image_height

    # Calculate minimum tiles needed based on image resolution
    # We want to avoid downscaling the image too much
    min_tiles_w = max(1, math.ceil(image_width / TILE_SIZE))
    min_tiles_h = max(1, math.ceil(image_height / TILE_SIZE))
    resolution_based_min = min_tiles_w * min_tiles_h

    # Adjust min_tiles to ensure we preserve resolution when possible
    effective_min = max(min_tiles, min(resolution_based_min, max_tiles))

    # Find best tile configuration
    best_config = (1, 1)
    best_score = float("inf")

    for total in range(effective_min, max_tiles + 1):
        for w in range(1, total + 1):
            if total % w == 0:
                h = total // w
                config_ratio = w / h
                ratio_diff = abs(config_ratio - aspect_ratio)

                # Score considers both aspect ratio match and resolution preservation
                # Lower score is better
                # Penalize configurations that don't match resolution needs
                resolution_penalty = 0.0
                if w < min_tiles_w:
                    resolution_penalty += (min_tiles_w - w) * 0.5
                if h < min_tiles_h:
                    resolution_penalty += (min_tiles_h - h) * 0.5

                score = ratio_diff + resolution_penalty

                if score < best_score:
                    best_score = score
                    best_config = (w, h)

    num_tiles_w, num_tiles_h = best_config
    total_tiles = num_tiles_w * num_tiles_h

    if use_thumbnail:
        total_tiles += 1

    return num_tiles_w, num_tiles_h, total_tiles


def build_token_boxes(
    image_width: int,
    image_height: int,
    num_tiles_w: int,
    num_tiles_h: int,
    seq_start: int,
    use_thumbnail: bool = True,
) -> Tuple[List[Dict], int, int, int]:
    """
    Build token-to-pixel mapping for InternVL3 with multi-tile images.

    Args:
        image_width: Original image width
        image_height: Original image height
        num_tiles_w: Number of tiles horizontally
        num_tiles_h: Number of tiles vertically
        seq_start: Starting position in sequence
        use_thumbnail: Whether thumbnail tile is included

    Returns:
        token_boxes: List of dicts with token position and pixel coordinates
        total_tok_rows: Total token rows across all tiles
        total_tok_cols: Total token columns across all tiles
        total_tokens: Total number of tokens
    """
    boxes = []
    seq_idx = seq_start

    # Calculate scaling factors for mapping tokens to original image
    tile_w = image_width / num_tiles_w
    tile_h = image_height / num_tiles_h

    # Token to pixel scale within each tile
    token_scale_w = tile_w / TOKEN_GRID_SIZE
    token_scale_h = tile_h / TOKEN_GRID_SIZE

    # Process each tile
    for tile_row in range(num_tiles_h):
        for tile_col in range(num_tiles_w):
            # Tile's position in the original image
            tile_x0 = tile_col * tile_w
            tile_y0 = tile_row * tile_h

            # Generate tokens for this tile (16x16 = 256 tokens)
            for local_row in range(TOKEN_GRID_SIZE):
                for local_col in range(TOKEN_GRID_SIZE):
                    # Calculate pixel coordinates in original image
                    x0 = tile_x0 + local_col * token_scale_w
                    y0 = tile_y0 + local_row * token_scale_h
                    x1 = x0 + token_scale_w
                    y1 = y0 + token_scale_h

                    # Global row/col across all tiles
                    global_row = tile_row * TOKEN_GRID_SIZE + local_row
                    global_col = tile_col * TOKEN_GRID_SIZE + local_col

                    boxes.append(
                        {
                            "seq_idx": seq_idx,
                            "row": global_row,
                            "col": global_col,
                            "tile_idx": tile_row * num_tiles_w + tile_col,
                            "local_row": local_row,
                            "local_col": local_col,
                            "x0": int(x0),
                            "y0": int(y0),
                            "x1": int(min(x1, image_width)),
                            "y1": int(min(y1, image_height)),
                        }
                    )
                    seq_idx += 1

    # If thumbnail is used, it's a downscaled version of the entire image
    # Its tokens cover the whole image but at lower resolution
    if use_thumbnail:
        thumb_scale_w = image_width / TOKEN_GRID_SIZE
        thumb_scale_h = image_height / TOKEN_GRID_SIZE

        for local_row in range(TOKEN_GRID_SIZE):
            for local_col in range(TOKEN_GRID_SIZE):
                x0 = local_col * thumb_scale_w
                y0 = local_row * thumb_scale_h
                x1 = x0 + thumb_scale_w
                y1 = y0 + thumb_scale_h

                boxes.append(
                    {
                        "seq_idx": seq_idx,
                        "row": local_row,
                        "col": local_col,
                        "tile_idx": num_tiles_w * num_tiles_h,  # Thumbnail tile
                        "local_row": local_row,
                        "local_col": local_col,
                        "x0": int(x0),
                        "y0": int(y0),
                        "x1": int(min(x1, image_width)),
                        "y1": int(min(y1, image_height)),
                        "is_thumbnail": True,
                    }
                )
                seq_idx += 1

    # Calculate total grid dimensions
    total_tok_rows = num_tiles_h * TOKEN_GRID_SIZE
    total_tok_cols = num_tiles_w * TOKEN_GRID_SIZE
    total_tokens = len(boxes)

    return boxes, total_tok_rows, total_tok_cols, total_tokens


def build_token_boxes_dataclass(
    image_width: int,
    image_height: int,
    num_tiles_w: int,
    num_tiles_h: int,
    seq_start: int,
    use_thumbnail: bool = True,
) -> Tuple[List[TokenBox], int, int, int]:
    """
    Build token-to-pixel mapping returning TokenBox dataclass instances.

    Args:
        image_width: Original image width
        image_height: Original image height
        num_tiles_w: Number of tiles horizontally
        num_tiles_h: Number of tiles vertically
        seq_start: Starting position in sequence
        use_thumbnail: Whether thumbnail tile is included

    Returns:
        token_boxes: List of TokenBox instances
        total_tok_rows: Total token rows
        total_tok_cols: Total token columns
        total_tokens: Total number of tokens
    """
    # Get dict version and convert
    boxes_dict, tok_rows, tok_cols, total = build_token_boxes(
        image_width, image_height, num_tiles_w, num_tiles_h, seq_start, use_thumbnail
    )

    boxes = []
    for box in boxes_dict:
        boxes.append(
            TokenBox(
                seq_idx=box["seq_idx"],
                row=box["row"],
                col=box["col"],
                x0=box["x0"],
                y0=box["y0"],
                x1=box["x1"],
                y1=box["y1"],
            )
        )

    return boxes, tok_rows, tok_cols, total


def create_attention_mask(
    attention_weights: np.ndarray,
    token_boxes: List[Dict],
    image_size: Tuple[int, int],
    normalize: bool = True,
    aggregation: str = "max",
) -> np.ndarray:
    """
    Create soft segmentation mask from attention weights for multi-tile images.

    Because InternVL3 uses multiple tiles with overlapping coverage from
    the thumbnail, we need to aggregate attention from multiple tokens
    that map to the same pixel region.

    This function returns a continuous (soft) mask in [0, 1] range, preserving
    the attention magnitude information. Use `binarize_mask` from base.py
    to convert to binary mask when needed.

    Args:
        attention_weights: Attention weights for image tokens
        token_boxes: Token-to-pixel mapping
        image_size: Original image size (width, height)
        normalize: If True, normalize mask to [0, 1] range (default: True)
        aggregation: How to aggregate overlapping regions ('max', 'mean')

    Returns:
        Soft segmentation mask at original image size with values in [0, 1]
    """
    width, height = image_size
    mask = np.zeros((height, width), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    # Fill mask using token boxes
    for i, box in enumerate(token_boxes):
        if i < len(attention_weights):
            score = attention_weights[i]
            x0, y0, x1, y1 = box["x0"], box["y0"], box["x1"], box["y1"]

            # Clamp coordinates
            x0 = max(0, min(x0, width))
            x1 = max(0, min(x1, width))
            y0 = max(0, min(y0, height))
            y1 = max(0, min(y1, height))

            if x1 > x0 and y1 > y0:
                if aggregation == "max":
                    mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], score)
                elif aggregation == "mean":
                    mask[y0:y1, x0:x1] += score
                    counts[y0:y1, x0:x1] += 1

    # Average if using mean aggregation
    if aggregation == "mean":
        counts = np.maximum(counts, 1)  # Avoid division by zero
        mask = mask / counts

    # Normalize to [0, 1] range
    if normalize and mask.max() > 0:
        mask = mask / mask.max()

    return mask.astype(np.float32)


def aggregate_attention_maps(
    attention_results: List[Dict],
    token_boxes: List[Dict],
    num_tiles_w: int,
    num_tiles_h: int,
    use_thumbnail: bool = True,
    aggregation: str = "weighted_mean",
) -> np.ndarray:
    """
    Aggregate attention maps from multiple heads/layers for InternVL3.

    Args:
        attention_results: List of attention analysis results per layer
        token_boxes: Token-to-pixel mapping
        num_tiles_w: Number of horizontal tiles
        num_tiles_h: Number of vertical tiles
        use_thumbnail: Whether thumbnail was used
        aggregation: Aggregation method ('mean', 'max', 'weighted_mean')

    Returns:
        Aggregated attention map (flattened over all tokens)
    """
    num_main_tiles = num_tiles_w * num_tiles_h
    total_tokens = num_main_tiles * TOKENS_PER_TILE
    if use_thumbnail:
        total_tokens += TOKENS_PER_TILE

    all_maps = []
    weights = []

    for layer_data in attention_results:
        for head_data in layer_data["heads"]:
            attn_map = head_data["attention_map"]
            metrics = head_data["metrics"]

            # Ensure correct size
            if len(attn_map) == total_tokens:
                all_maps.append(attn_map)

                if aggregation == "weighted_mean":
                    weight = 1.0 / (metrics["entropy"] + 1e-6)
                    weights.append(weight)

    if not all_maps:
        return np.zeros(total_tokens)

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


def get_tile_attention_breakdown(
    attention_weights: np.ndarray,
    num_tiles_w: int,
    num_tiles_h: int,
    use_thumbnail: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Break down attention weights by tile for analysis.

    Args:
        attention_weights: Flattened attention weights for all tokens
        num_tiles_w: Number of horizontal tiles
        num_tiles_h: Number of vertical tiles
        use_thumbnail: Whether thumbnail was used

    Returns:
        Dictionary with attention per tile and thumbnail
    """
    result = {}
    idx = 0

    # Main tiles
    for tile_row in range(num_tiles_h):
        for tile_col in range(num_tiles_w):
            tile_idx = tile_row * num_tiles_w + tile_col
            tile_attn = attention_weights[idx : idx + TOKENS_PER_TILE]
            result[f"tile_{tile_idx}"] = tile_attn.reshape(TOKEN_GRID_SIZE, TOKEN_GRID_SIZE)
            idx += TOKENS_PER_TILE

    # Thumbnail
    if use_thumbnail and idx < len(attention_weights):
        thumb_attn = attention_weights[idx : idx + TOKENS_PER_TILE]
        result["thumbnail"] = thumb_attn.reshape(TOKEN_GRID_SIZE, TOKEN_GRID_SIZE)

    return result
