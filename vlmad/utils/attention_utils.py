"""Attention processing utilities."""

import numpy as np
from scipy.stats import entropy
from scipy.ndimage import gaussian_filter
from typing import Optional, Tuple, Dict, Any
import torch
import logging

logger = logging.getLogger(__name__)


def calculate_entropy(attention_map: np.ndarray) -> float:
    """
    Calculate entropy-based clustering metric for attention map.
    
    Lower values indicate more clustered attention (better spatial localization).
    
    Args:
        attention_map: 2D attention map array
        
    Returns:
        Clustering score (lower = more clustered)
    """
    # Normalize to sum to 1
    norm_attn = attention_map.copy()
    if norm_attn.sum() > 0:
        norm_attn = norm_attn / norm_attn.sum()
    
    # Calculate Shannon entropy
    flat_attn = norm_attn.flatten()
    flat_attn = flat_attn[flat_attn > 0]  # Remove zeros for entropy calculation
    if len(flat_attn) == 0:
        return float('inf')
    
    shannon_entropy = entropy(flat_attn)
    
    # Apply Gaussian smoothing to detect spatial clusters
    smoothed_attn = gaussian_filter(norm_attn, sigma=1.0)
    
    # Calculate clustering ratio
    if norm_attn.max() > 0:
        cluster_ratio = smoothed_attn.max() / norm_attn.max()
    else:
        cluster_ratio = 0
    
    # Combine metrics (lower = more clustered)
    cluster_score = shannon_entropy - (cluster_ratio * 2)
    
    return cluster_score


class AttentionFilter:
    """Filter attention maps based on various criteria."""
    
    def __init__(
        self,
        attention_sum_threshold: float = 0.1,
        entropy_threshold: float = 3.0,
    ):
        """
        Initialize attention filter.
        
        Args:
            attention_sum_threshold: Minimum attention sum to keep
            entropy_threshold: Maximum entropy for clustered attention
        """
        self.attention_sum_threshold = attention_sum_threshold
        self.entropy_threshold = entropy_threshold
    
    def should_keep_attention(self, attention_map: np.ndarray) -> bool:
        """
        Determine if an attention map should be kept.
        
        Args:
            attention_map: Attention map to evaluate
            
        Returns:
            True if attention map passes filters
        """
        # Check attention sum
        attn_sum = attention_map.sum()
        if attn_sum < self.attention_sum_threshold:
            return False
        
        # Check entropy
        attn_entropy = calculate_entropy(attention_map)
        if attn_entropy > self.entropy_threshold:
            return False
        
        return True
    
    def filter_attention_heads(
        self,
        attention_weights: list,
        layer_indices: Optional[list] = None,
        head_indices: Optional[list] = None,
    ) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Filter attention heads based on criteria.
        
        Args:
            attention_weights: List of attention tensors per layer
            layer_indices: Specific layers to process
            head_indices: Specific heads to process
            
        Returns:
            Dictionary mapping (layer, head) to filtered attention maps
        """
        if layer_indices is None:
            layer_indices = list(range(len(attention_weights)))
        
        filtered_maps = {}
        
        for layer_idx in layer_indices:
            if layer_idx >= len(attention_weights):
                continue
            
            layer_attention = attention_weights[layer_idx]
            n_heads = layer_attention.shape[1]
            
            if head_indices is None:
                head_range = range(n_heads)
            else:
                head_range = [h for h in head_indices if h < n_heads]
            
            for head_idx in head_range:
                head_attention = layer_attention[0, head_idx].numpy()
                
                if self.should_keep_attention(head_attention):
                    filtered_maps[(layer_idx, head_idx)] = head_attention
        
        logger.info(f"Filtered {len(filtered_maps)} attention heads from {len(attention_weights)} layers")
        
        return filtered_maps


def combine_attention_maps(
    attention_maps: Dict[Tuple[int, int], np.ndarray],
    combination_method: str = "mean",
) -> Optional[np.ndarray]:
    """
    Combine multiple attention maps into a single map.
    
    Args:
        attention_maps: Dictionary of attention maps
        combination_method: Method to combine ("mean", "max", "sum")
        
    Returns:
        Combined attention map or None if empty
    """
    if not attention_maps:
        return None
    
    # Get first map to determine shape
    first_map = next(iter(attention_maps.values()))
    combined = np.zeros_like(first_map)
    
    if combination_method == "mean":
        for attn_map in attention_maps.values():
            combined += attn_map
        combined /= len(attention_maps)
    elif combination_method == "max":
        for attn_map in attention_maps.values():
            combined = np.maximum(combined, attn_map)
    elif combination_method == "sum":
        for attn_map in attention_maps.values():
            combined += attn_map
    else:
        raise ValueError(f"Unknown combination method: {combination_method}")
    
    return combined


def resize_attention_map(
    attention_map: np.ndarray,
    target_size: Tuple[int, int],
    interpolation: str = "cubic",
) -> np.ndarray:
    """
    Resize attention map to target size.
    
    Args:
        attention_map: Input attention map
        target_size: Target size (H, W)
        interpolation: Interpolation method
        
    Returns:
        Resized attention map
    """
    import cv2
    
    interp_methods = {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }
    
    method = interp_methods.get(interpolation, cv2.INTER_CUBIC)
    
    return cv2.resize(
        attention_map,
        (target_size[1], target_size[0]),
        interpolation=method,
    )