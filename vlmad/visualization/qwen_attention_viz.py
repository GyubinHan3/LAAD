#!/usr/bin/env python3
"""Visualization utilities for attention maps and results."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from typing import Dict, List, Optional, Tuple
import os


def visualize_attention_heads(
    image_path: str,
    attention_analyses: Dict[str, List[Dict]],
    token_mapping: List[Dict],
    grid_shape: Tuple[int, int],
    output_path: str,
    max_heads: int = 6
):
    """
    Visualize attention maps for multiple heads.
    
    Args:
        image_path: Path to original image
        attention_analyses: Attention analysis results per keyword
        token_mapping: Token-to-pixel mapping
        grid_shape: Shape of token grid (rows, cols)
        output_path: Path to save visualization
        max_heads: Maximum number of heads to visualize
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    
    # Create figure
    n_keywords = len(attention_analyses)
    fig, axes = plt.subplots(n_keywords, max_heads + 1, figsize=(20, 4 * n_keywords))
    
    if n_keywords == 1:
        axes = axes.reshape(1, -1)
        
    for kid, (keyword, analyses) in enumerate(attention_analyses.items()):
        if not analyses:
            continue
            
        # Show original image
        axes[kid, 0].imshow(image)
        axes[kid, 0].set_title(f'Original\nKeyword: "{keyword}"')
        axes[kid, 0].axis('off')
        
        # Get attention maps for first occurrence
        if analyses[0]['attention_analysis']:
            # Collect top attention maps
            all_heads = []
            for layer_data in analyses[0]['attention_analysis']:
                for head_data in layer_data['heads']:
                    all_heads.append({
                        'layer': layer_data['layer_idx'],
                        'head': head_data['head_idx'],
                        'attention': head_data['attention_map'],
                        'metrics': head_data['metrics']
                    })
                    
            # Sort by entropy (lower = more focused)
            all_heads.sort(key=lambda x: x['metrics']['entropy'])
            
            # Visualize top heads
            for hid, head_info in enumerate(all_heads[:max_heads]):
                attn_map = head_info['attention']
                
                # Reshape to grid
                if len(attn_map) == grid_shape[0] * grid_shape[1]:
                    attn_grid = attn_map.reshape(grid_shape)
                    
                    ax = axes[kid, hid + 1]
                    im = ax.imshow(attn_grid, cmap='hot', interpolation='nearest')
                    ax.set_title(f"L{head_info['layer']} H{head_info['head']}\n"
                                f"Sum: {head_info['metrics']['sum']:.3f}\n"
                                f"Entropy: {head_info['metrics']['entropy']:.3f}")
                    ax.axis('off')
                    
                    # Add colorbar
                    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cbar.ax.tick_params(labelsize=8)
                    
        # Hide unused axes
        for hid in range(len(all_heads), max_heads):
            axes[kid, hid + 1].axis('off')
            
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    

def visualize_segmentation_masks(
    image_path: str,
    masks: Dict[str, np.ndarray],
    output_path: str,
    alpha: float = 0.5
):
    """
    Visualize segmentation masks overlaid on original image.
    
    Args:
        image_path: Path to original image
        masks: Dictionary of segmentation masks
        output_path: Path to save visualization
        alpha: Transparency for overlay
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    
    # Create figure
    n_masks = len(masks)
    cols = min(3, n_masks)
    rows = (n_masks + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows))
    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]
        
    axes = [ax for row in axes for ax in row]
    
    for idx, (mask_name, mask) in enumerate(masks.items()):
        ax = axes[idx]
        
        # Create overlay
        overlay = image_np.copy()
        mask_rgb = np.zeros_like(image_np)
        mask_rgb[:, :, 0] = mask * 255  # Red channel
        
        # Blend
        blended = overlay.astype(float)
        mask_indices = mask > 0
        blended[mask_indices] = (
            (1 - alpha) * overlay[mask_indices] +
            alpha * mask_rgb[mask_indices]
        )
        
        ax.imshow(blended.astype(np.uint8))
        ax.set_title(mask_name)
        ax.axis('off')
        
    # Hide unused axes
    for idx in range(n_masks, len(axes)):
        axes[idx].axis('off')
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    

def plot_attention_statistics(
    attention_analyses: Dict[str, List[Dict]],
    output_path: str
):
    """
    Plot statistics of attention across layers and heads.
    
    Args:
        attention_analyses: Attention analysis results
        output_path: Path to save plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Collect statistics
    layer_sums = {}
    layer_entropies = {}
    
    for keyword, analyses in attention_analyses.items():
        for analysis in analyses:
            for layer_data in analysis['attention_analysis']:
                layer_idx = layer_data['layer_idx']
                
                if layer_idx not in layer_sums:
                    layer_sums[layer_idx] = []
                    layer_entropies[layer_idx] = []
                    
                for head_data in layer_data['heads']:
                    layer_sums[layer_idx].append(head_data['metrics']['sum'])
                    layer_entropies[layer_idx].append(head_data['metrics']['entropy'])
                    
    # Plot average sum per layer
    layers = sorted(layer_sums.keys())
    avg_sums = [np.mean(layer_sums[l]) for l in layers]
    std_sums = [np.std(layer_sums[l]) for l in layers]
    
    ax1.errorbar(layers, avg_sums, yerr=std_sums, marker='o', capsize=5)
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Average Attention Sum')
    ax1.set_title('Attention Sum Across Layers')
    ax1.grid(True, alpha=0.3)
    
    # Plot average entropy per layer
    avg_entropies = [np.mean(layer_entropies[l]) for l in layers]
    std_entropies = [np.std(layer_entropies[l]) for l in layers]
    
    ax2.errorbar(layers, avg_entropies, yerr=std_entropies, marker='o', capsize=5, color='orange')
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Average Entropy')
    ax2.set_title('Attention Entropy Across Layers')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    

def create_summary_visualization(
    results: Dict[str, any],
    output_dir: str
):
    """Create comprehensive visualization of all results."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Visualize attention heads
    if 'attention_analyses' in results and results['attention_analyses']:
        visualize_attention_heads(
            results['image_path'],
            results['attention_analyses'],
            results['token_mapping'],
            results['image_info']['token_grid'],
            os.path.join(output_dir, 'attention_heads.png')
        )
        
        # Plot statistics
        plot_attention_statistics(
            results['attention_analyses'],
            os.path.join(output_dir, 'attention_statistics.png')
        )
        
    # Visualize segmentation masks
    if 'segmentation_masks' in results and results['segmentation_masks']:
        visualize_segmentation_masks(
            results['image_path'],
            results['segmentation_masks'],
            os.path.join(output_dir, 'segmentation_masks.png')
        )