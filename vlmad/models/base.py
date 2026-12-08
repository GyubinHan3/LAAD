"""Base classes for VLMAD models."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch
from PIL import Image


class BaseAnomalyDetector(ABC):
    """Abstract base class for anomaly detection models."""
    
    def __init__(
        self,
        model_name: str,
        attention_sum_threshold: float = 0.1,
        entropy_threshold: float = 3.0,
        device: str = "cuda",
    ):
        """
        Initialize base anomaly detector.
        
        Args:
            model_name: Name of the model to use
            attention_sum_threshold: Threshold for filtering by attention sum
            entropy_threshold: Threshold for filtering by entropy
            device: Device to use for computation
        """
        self.model_name = model_name
        self.attention_sum_threshold = attention_sum_threshold
        self.entropy_threshold = entropy_threshold
        self.device = device
        self.model = None
        self.processor = None
        
    @abstractmethod
    def setup_model(self):
        """Setup model and processor."""
        pass
    
    @abstractmethod
    def setup_attention_hooks(self):
        """Setup hooks to capture attention weights."""
        pass
    
    @abstractmethod
    def process_image_for_anomaly(
        self, image_path: str, prompt: str
    ) -> Dict[str, Any]:
        """Process an image for anomaly detection."""
        pass
    
    @abstractmethod
    def extract_attention_maps(
        self, metadata: Dict[str, Any], layer_indices: Optional[List[int]] = None
    ) -> np.ndarray:
        """Extract and process attention maps."""
        pass
    
    def attention_to_segmentation_mask(
        self,
        attention_map: np.ndarray,
        target_size: Tuple[int, int],
        threshold_percentile: float = 90,
    ) -> np.ndarray:
        """
        Convert attention map to binary segmentation mask.
        
        Args:
            attention_map: Attention map array
            target_size: Target size (H, W) for the mask
            threshold_percentile: Percentile for thresholding
            
        Returns:
            Binary segmentation mask
        """
        if attention_map is None:
            return np.zeros(target_size, dtype=np.uint8)
        
        import cv2
        from scipy.ndimage import gaussian_filter
        
        # Resize attention map to target size
        attention_resized = cv2.resize(
            attention_map, (target_size[1], target_size[0]), interpolation=cv2.INTER_CUBIC
        )
        
        # Normalize
        if attention_resized.max() > 0:
            attention_resized = attention_resized / attention_resized.max()
        
        # Apply Gaussian blur for smoother boundaries
        attention_smooth = gaussian_filter(attention_resized, sigma=2.0)
        
        # Threshold based on percentile
        threshold = np.percentile(attention_smooth, threshold_percentile)
        mask = (attention_smooth > threshold).astype(np.uint8) * 255
        
        # Apply morphological operations for cleaner masks
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask