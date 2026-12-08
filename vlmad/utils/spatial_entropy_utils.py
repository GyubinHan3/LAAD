#!/usr/bin/env python3
"""
Spatial entropy utilities for attention map analysis.
Implements Leibovici and Altieri spatial entropy methods.

Based on theoretical foundations from:
- Leibovici (2009): "Defining spatial entropy from multivariate distributions of co-occurrences"
- Altieri et al. (2018): "A new approach to spatial entropy measures"
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import entropy as scipy_entropy
from typing import Tuple, Dict, Optional, Union, List
import warnings


class SpatialEntropyResult:
    """Container for spatial entropy results."""
    
    def __init__(self, entropy: float, adj_matrix: np.ndarray, **kwargs):
        self.entropy = entropy
        self.adj_matrix = adj_matrix
        # Store additional attributes
        for key, value in kwargs.items():
            setattr(self, key, value)


def leibovici_entropy(
    attention_map: np.ndarray,
    d: float = 2.0,
    base: Optional[float] = None,
    threshold: float = 0.01
) -> SpatialEntropyResult:
    """
    Calculate Leibovici's spatial entropy for a 2D attention map.
    
    This method considers the co-occurrence of values within a specified distance.
    Lower entropy indicates more spatial clustering.
    
    Args:
        attention_map: 2D numpy array of attention weights
        d: Distance threshold for defining spatial proximity
        base: Base of logarithm (None for natural log)
        threshold: Threshold for binarizing attention map
        
    Returns:
        SpatialEntropyResult with entropy value and adjacency matrix
    """
    h, w = attention_map.shape
    
    # Create binary map
    binary_map = (attention_map > threshold).astype(int)
    
    # Get coordinates and values
    coords = np.array([(i, j) for i in range(h) for j in range(w)])
    values = binary_map.flatten()
    
    # Calculate pairwise distances
    distances = cdist(coords, coords)
    
    # Create adjacency matrix based on distance threshold
    adj_matrix = (distances <= d) & (distances > 0)
    
    # Count co-occurrences for each pair type
    # Types: (0,0), (0,1), (1,0), (1,1)
    pair_counts = {}
    total_pairs = 0
    
    for i in range(len(values)):
        for j in range(len(values)):
            if adj_matrix[i, j]:
                pair_type = (values[i], values[j])
                pair_counts[pair_type] = pair_counts.get(pair_type, 0) + 1
                total_pairs += 1
    
    if total_pairs == 0:
        # No adjacent pairs within distance d
        return SpatialEntropyResult(
            entropy=0.0,
            adj_matrix=adj_matrix,
            pairs_counts=pair_counts
        )
    
    # Calculate probabilities
    probs = []
    for count in pair_counts.values():
        if count > 0:
            probs.append(count / total_pairs)
    
    # Calculate entropy
    if probs:
        entropy_val = scipy_entropy(probs, base=base)
    else:
        entropy_val = 0.0
    
    return SpatialEntropyResult(
        entropy=float(entropy_val),
        adj_matrix=adj_matrix,
        pairs_counts=pair_counts
    )


def altieri_entropy(
    attention_map: np.ndarray,
    cut: Union[int, List[float]] = 3,
    base: Optional[float] = None
) -> SpatialEntropyResult:
    """
    Calculate Altieri's spatial entropy for a 2D attention map.
    
    This method uses distance intervals to define spatial relationships
    and decomposes entropy into mutual information and residual components.
    
    Args:
        attention_map: 2D numpy array of attention weights
        cut: Either number of intervals or list of interval boundaries
        base: Base of logarithm (None for natural log)
        
    Returns:
        SpatialEntropyResult with total entropy, mutual info, and residue
    """
    h, w = attention_map.shape
    
    # Normalize attention map to [0, 1]
    if attention_map.max() > attention_map.min():
        norm_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    else:
        norm_map = attention_map
    
    # Get coordinates and values
    coords = np.array([(i, j) for i in range(h) for j in range(w)])
    values = norm_map.flatten()
    
    # Calculate pairwise distances
    distances = cdist(coords, coords)
    max_dist = distances.max()
    
    # Define distance intervals
    if isinstance(cut, int):
        # Create evenly spaced intervals
        intervals = np.linspace(0, max_dist, cut + 1)
    else:
        # Use provided intervals
        intervals = np.array(cut)
        if intervals[0] > 0:
            intervals = np.concatenate([[0], intervals])
        if intervals[-1] < max_dist:
            intervals = np.concatenate([intervals, [max_dist]])
    
    # Create interval labels for each pair
    n_intervals = len(intervals) - 1
    interval_matrix = np.zeros_like(distances, dtype=int)
    
    for k in range(n_intervals):
        mask = (distances >= intervals[k]) & (distances < intervals[k + 1])
        interval_matrix[mask] = k
    
    # Discretize values into bins
    n_bins = 10  # Number of value bins
    value_bins = np.linspace(0, 1, n_bins + 1)
    value_labels = np.digitize(values, value_bins[1:-1])
    
    # Count occurrences for joint distribution P(X_i, X_j, D_ij)
    # where X_i, X_j are value bins and D_ij is distance interval
    joint_counts = {}
    total_counts = 0
    
    for i in range(len(values)):
        for j in range(i + 1, len(values)):  # Only upper triangle to avoid double counting
            xi = value_labels[i]
            xj = value_labels[j]
            dij = interval_matrix[i, j]
            
            key = (xi, xj, dij)
            joint_counts[key] = joint_counts.get(key, 0) + 1
            total_counts += 1
    
    if total_counts == 0:
        return SpatialEntropyResult(
            entropy=0.0,
            mutual_info=0.0,
            residue=0.0,
            adj_matrix=interval_matrix
        )
    
    # Calculate probabilities
    joint_probs = {k: v / total_counts for k, v in joint_counts.items()}
    
    # Calculate marginal probabilities
    # P(X_i, X_j)
    value_pair_probs = {}
    # P(D_ij)
    distance_probs = {}
    
    for (xi, xj, dij), prob in joint_probs.items():
        value_pair = (xi, xj)
        value_pair_probs[value_pair] = value_pair_probs.get(value_pair, 0) + prob
        distance_probs[dij] = distance_probs.get(dij, 0) + prob
    
    # Calculate mutual information I(X_i,X_j ; D_ij)
    mutual_info = 0.0
    for (xi, xj, dij), p_joint in joint_probs.items():
        p_values = value_pair_probs.get((xi, xj), 0)
        p_distance = distance_probs.get(dij, 0)
        
        if p_joint > 0 and p_values > 0 and p_distance > 0:
            mutual_info += p_joint * np.log(p_joint / (p_values * p_distance))
    
    if base is not None:
        mutual_info = mutual_info / np.log(base)
    
    # Calculate residual entropy H(X_i,X_j | D_ij)
    residue_entropy = 0.0
    for dij in distance_probs:
        # Conditional entropy for this distance interval
        conditional_entropy = 0.0
        p_d = distance_probs[dij]
        
        for (xi, xj, d) in joint_probs:
            if d == dij and joint_probs[(xi, xj, d)] > 0:
                p_joint = joint_probs[(xi, xj, d)]
                p_cond = p_joint / p_d if p_d > 0 else 0
                if p_cond > 0:
                    conditional_entropy -= p_cond * np.log(p_cond)
        
        residue_entropy += p_d * conditional_entropy
    
    if base is not None:
        residue_entropy = residue_entropy / np.log(base)
    
    # Total spatial entropy
    total_entropy = mutual_info + residue_entropy
    
    return SpatialEntropyResult(
        entropy=float(total_entropy),
        mutual_info=float(mutual_info),
        residue=float(residue_entropy),
        adj_matrix=interval_matrix
    )


def batty_entropy(
    attention_map: np.ndarray,
    base: Optional[float] = None,
    threshold: float = 0.01
) -> float:
    """
    Calculate Batty's spatial entropy (1974).
    
    This is a simpler spatial entropy that considers the proportion
    of adjacent pairs that have the same value.
    
    Args:
        attention_map: 2D numpy array
        base: Base of logarithm
        threshold: Threshold for binarizing
        
    Returns:
        Entropy value
    """
    # Create binary map
    binary = (attention_map > threshold).astype(int)
    
    # Count adjacent pairs (4-connectivity)
    h, w = binary.shape
    same_pairs = 0
    total_pairs = 0
    
    # Horizontal pairs
    for i in range(h):
        for j in range(w - 1):
            if binary[i, j] == binary[i, j + 1]:
                same_pairs += 1
            total_pairs += 1
    
    # Vertical pairs
    for i in range(h - 1):
        for j in range(w):
            if binary[i, j] == binary[i + 1, j]:
                same_pairs += 1
            total_pairs += 1
    
    if total_pairs == 0:
        return 0.0
    
    # Calculate proportions
    p_same = same_pairs / total_pairs
    p_diff = 1 - p_same
    
    # Calculate entropy
    entropy_val = 0.0
    for p in [p_same, p_diff]:
        if p > 0:
            entropy_val -= p * np.log(p)
    
    if base is not None:
        entropy_val = entropy_val / np.log(base)
    
    return float(entropy_val)


def karlstrom_entropy(
    attention_map: np.ndarray,
    window_size: int = 3,
    base: Optional[float] = None
) -> np.ndarray:
    """
    Calculate Karlstrom's local spatial entropy.
    
    This method computes entropy within local windows, providing
    a spatial map of local heterogeneity.
    
    Args:
        attention_map: 2D numpy array
        window_size: Size of sliding window (must be odd)
        base: Base of logarithm
        
    Returns:
        2D array of local entropy values
    """
    if window_size % 2 == 0:
        raise ValueError("Window size must be odd")
    
    h, w = attention_map.shape
    pad = window_size // 2
    
    # Pad the array
    padded = np.pad(attention_map, pad, mode='reflect')
    
    # Output array
    entropy_map = np.zeros((h, w))
    
    # Compute entropy for each window
    for i in range(h):
        for j in range(w):
            # Extract window
            window = padded[i:i+window_size, j:j+window_size]
            
            # Flatten and normalize
            values = window.flatten()
            if values.max() > values.min():
                values = (values - values.min()) / (values.max() - values.min())
            
            # Compute histogram
            hist, _ = np.histogram(values, bins=10, range=(0, 1))
            hist = hist[hist > 0]
            
            if len(hist) > 0:
                probs = hist / hist.sum()
                entropy_map[i, j] = scipy_entropy(probs, base=base)
    
    return entropy_map


# Convenience function to calculate all spatial entropies
def calculate_all_spatial_entropies(
    attention_map: np.ndarray,
    leibovici_d: float = 2.0,
    altieri_cut: Union[int, List[float]] = 3,
    threshold: float = 0.01
) -> Dict[str, float]:
    """
    Calculate all spatial entropy metrics for comparison.
    
    Args:
        attention_map: 2D numpy array of attention weights
        leibovici_d: Distance threshold for Leibovici
        altieri_cut: Number of intervals or boundaries for Altieri
        threshold: Threshold for binarization
        
    Returns:
        Dictionary with entropy values for each method
    """
    results = {}
    
    # Leibovici entropy
    leib_result = leibovici_entropy(attention_map, d=leibovici_d, threshold=threshold)
    results['leibovici'] = leib_result.entropy
    
    # Altieri entropy
    alt_result = altieri_entropy(attention_map, cut=altieri_cut)
    results['altieri_total'] = alt_result.entropy
    results['altieri_mutual_info'] = alt_result.mutual_info
    results['altieri_residue'] = alt_result.residue
    
    # Batty entropy
    results['batty'] = batty_entropy(attention_map, threshold=threshold)
    
    # Karlstrom mean entropy
    karlstrom_map = karlstrom_entropy(attention_map)
    results['karlstrom_mean'] = float(karlstrom_map.mean())
    results['karlstrom_std'] = float(karlstrom_map.std())
    
    return results