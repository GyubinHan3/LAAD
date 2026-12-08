"""Attention visualization utilities."""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from typing import Optional, Tuple, List
import matplotlib.cm as cm


def create_heatmap_overlay(
    image: np.ndarray,
    attention_map: np.ndarray,
    alpha: float = 0.4,
    colormap: str = 'jet'
) -> np.ndarray:
    """
    Create heatmap overlay on image.
    
    Args:
        image: Original image (H, W, 3)
        attention_map: Attention map (H, W)
        alpha: Overlay transparency
        colormap: Matplotlib colormap name
        
    Returns:
        Overlayed image
    """
    # Ensure image is RGB
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Resize attention map to image size
    if attention_map.shape != image.shape[:2]:
        attention_map = cv2.resize(
            attention_map, 
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_CUBIC
        )
    
    # Normalize attention map
    if attention_map.max() > attention_map.min():
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    
    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap = cmap(attention_map)[:, :, :3]  # Remove alpha channel
    heatmap = (heatmap * 255).astype(np.uint8)
    
    # Create overlay
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    
    return overlay


def visualize_attention(
    image_path: str,
    attention_map: np.ndarray,
    save_path: Optional[str] = None,
    title: str = "Attention Visualization"
) -> None:
    """
    Visualize attention map on image.
    
    Args:
        image_path: Path to original image
        attention_map: Attention map array
        save_path: Optional path to save visualization
        title: Plot title
    """
    # Load image
    image = np.array(Image.open(image_path).convert('RGB'))
    
    # Create overlay
    overlay = create_heatmap_overlay(image, attention_map)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    
    # Attention map
    im = axes[1].imshow(attention_map, cmap='jet')
    axes[1].set_title("Attention Map")
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)
    
    # Overlay
    axes[2].imshow(overlay)
    axes[2].set_title("Attention Overlay")
    axes[2].axis('off')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_multi_head_attention(
    attention_maps: List[Tuple[int, int, np.ndarray]],
    image_path: str,
    save_path: Optional[str] = None,
    max_heads: int = 16
) -> None:
    """
    Visualize multiple attention heads.
    
    Args:
        attention_maps: List of (layer_idx, head_idx, attention_map)
        image_path: Path to original image
        save_path: Optional save path
        max_heads: Maximum number of heads to display
    """
    # Load image
    image = np.array(Image.open(image_path).convert('RGB'))
    
    # Limit number of heads
    if len(attention_maps) > max_heads:
        attention_maps = attention_maps[:max_heads]
    
    # Calculate grid size
    n_heads = len(attention_maps)
    cols = min(4, n_heads)
    rows = (n_heads + cols - 1) // cols
    
    # Create figure
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    for idx, (layer_idx, head_idx, attn_map) in enumerate(attention_maps):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        # Create overlay
        overlay = create_heatmap_overlay(image, attn_map)
        
        ax.imshow(overlay)
        ax.set_title(f"Layer {layer_idx}, Head {head_idx}")
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(n_heads, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle("Multi-Head Attention Visualization", fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def visualize_results(
    image_path: str,
    attention_map: Optional[np.ndarray],
    predicted_mask: np.ndarray,
    ground_truth_mask: Optional[np.ndarray] = None,
    metrics: Optional[dict] = None,
    save_path: Optional[str] = None
) -> None:
    """
    Comprehensive visualization of anomaly detection results.
    
    Args:
        image_path: Path to original image
        attention_map: Attention map (optional)
        predicted_mask: Predicted segmentation mask
        ground_truth_mask: Ground truth mask (optional)
        metrics: Dictionary of metrics (optional)
        save_path: Save path (optional)
    """
    # Load image
    image = np.array(Image.open(image_path).convert('RGB'))
    
    # Determine number of subplots
    n_plots = 2  # Image and predicted mask
    if attention_map is not None:
        n_plots += 1
    if ground_truth_mask is not None:
        n_plots += 1
    
    # Create figure
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 5))
    if n_plots == 1:
        axes = [axes]
    
    idx = 0
    
    # Original image
    axes[idx].imshow(image)
    axes[idx].set_title("Original Image")
    axes[idx].axis('off')
    idx += 1
    
    # Attention map
    if attention_map is not None:
        overlay = create_heatmap_overlay(image, attention_map)
        axes[idx].imshow(overlay)
        axes[idx].set_title("Attention Overlay")
        axes[idx].axis('off')
        idx += 1
    
    # Predicted mask
    axes[idx].imshow(predicted_mask, cmap='gray')
    axes[idx].set_title("Predicted Mask")
    axes[idx].axis('off')
    idx += 1
    
    # Ground truth mask
    if ground_truth_mask is not None:
        axes[idx].imshow(ground_truth_mask, cmap='gray')
        axes[idx].set_title("Ground Truth")
        axes[idx].axis('off')
    
    # Add metrics as text
    if metrics:
        metrics_text = "\n".join([f"{k}: {v:.3f}" for k, v in metrics.items()])
        fig.text(0.02, 0.02, metrics_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.8))
    
    plt.suptitle("Anomaly Detection Results", fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    else:
        plt.show()