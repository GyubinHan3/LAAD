"""Data utility functions for VLMAD."""

import os
from typing import Union, Optional, Tuple
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


def load_image(image_path: str) -> Optional[Image.Image]:
    """
    Load an image from file path.
    
    Args:
        image_path: Path to the image file
        
    Returns:
        PIL Image object or None if loading fails
    """
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        return image
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def process_image(
    image: Union[str, Image.Image],
    target_size: Optional[Tuple[int, int]] = None,
    normalize: bool = True,
) -> Optional[torch.Tensor]:
    """
    Process an image for model input.
    
    Args:
        image: Image path or PIL Image
        target_size: Target size (H, W) for resizing
        normalize: Whether to normalize the image
        
    Returns:
        Processed image tensor or None
    """
    # Load image if path provided
    if isinstance(image, str):
        image = load_image(image)
        if image is None:
            return None
    
    # Define transforms
    transform_list = []
    
    if target_size is not None:
        transform_list.append(transforms.Resize(target_size))
    
    transform_list.append(transforms.ToTensor())
    
    if normalize:
        # ImageNet normalization
        transform_list.append(
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )
    
    transform = transforms.Compose(transform_list)
    
    try:
        return transform(image)
    except Exception as e:
        print(f"Error processing image: {e}")
        return None


def create_image_batch(
    image_paths: list,
    target_size: Optional[Tuple[int, int]] = None,
    normalize: bool = True,
) -> Optional[torch.Tensor]:
    """
    Create a batch of processed images.
    
    Args:
        image_paths: List of image paths
        target_size: Target size for all images
        normalize: Whether to normalize
        
    Returns:
        Batch tensor or None
    """
    images = []
    
    for path in image_paths:
        img_tensor = process_image(path, target_size, normalize)
        if img_tensor is not None:
            images.append(img_tensor)
    
    if not images:
        return None
    
    return torch.stack(images)


def resize_image(
    image: Image.Image,
    max_size: int = 1024,
    keep_aspect_ratio: bool = True,
) -> Image.Image:
    """
    Resize image with optional aspect ratio preservation.
    
    Args:
        image: PIL Image
        max_size: Maximum dimension size
        keep_aspect_ratio: Whether to maintain aspect ratio
        
    Returns:
        Resized image
    """
    if keep_aspect_ratio:
        # Calculate new size maintaining aspect ratio
        width, height = image.size
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))
        
        return image.resize((new_width, new_height), Image.LANCZOS)
    else:
        return image.resize((max_size, max_size), Image.LANCZOS)