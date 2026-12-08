#!/usr/bin/env python3
"""Abstract base classes for attention extractors and classification pipelines.

This module defines the common interface that all model-specific implementations
must follow, enabling a unified API across different VLM models.
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class AttentionAnalysisResult:
    """Result from analyzing attention for a single token.

    Attributes:
        token_position: Position of the token in generated sequence
        token_text: Text representation of the token
        layer_results: List of attention analysis per layer
    """

    token_position: int
    token_text: str
    layer_results: List[Dict[str, Any]]


@dataclass
class ImageInfo:
    """Information about the processed image.

    Attributes:
        original_size: Original image size (width, height)
        resized_size: Resized image size for model (width, height)
        n_image_tokens: Number of image tokens in the sequence
        image_token_range: Start and end indices of image tokens
        token_grid: Grid dimensions of image tokens (rows, cols)
        pixels_per_token: Number of pixels per token (e.g., 28 for Qwen2.5-VL, 32 for Qwen3-VL)
    """

    original_size: Tuple[int, int]
    resized_size: Tuple[int, int]
    n_image_tokens: int
    image_token_range: Tuple[int, int]
    token_grid: Tuple[int, int]
    pixels_per_token: int


@dataclass
class TokenBox:
    """Mapping from a token to its pixel region.

    Attributes:
        seq_idx: Index in the sequence
        row: Row in the token grid
        col: Column in the token grid
        x0, y0, x1, y1: Pixel coordinates of the bounding box
    """

    seq_idx: int
    row: int
    col: int
    x0: int
    y0: int
    x1: int
    y1: int

    def to_dict(self) -> Dict[str, int]:
        """Convert to dictionary."""
        return {
            "seq_idx": self.seq_idx,
            "row": self.row,
            "col": self.col,
            "x0": self.x0,
            "y0": self.y0,
            "x1": self.x1,
            "y1": self.y1,
        }


def binarize_mask(
    soft_mask: np.ndarray,
    threshold: float = 0.5,
    output_dtype: np.dtype = np.uint8,
) -> np.ndarray:
    """Convert a soft (continuous) mask to a binary mask.

    Args:
        soft_mask: Continuous mask with values in [0, 1] range
        threshold: Threshold for binarization (default: 0.5)
        output_dtype: Output data type (default: np.uint8)

    Returns:
        Binary mask with values 0 or 255 (for uint8) or 0/1 (for float types)
    """
    if output_dtype == np.uint8:
        # Return 0 or 255 for image saving compatibility
        return ((soft_mask > threshold) * 255).astype(np.uint8)
    else:
        return (soft_mask > threshold).astype(output_dtype)


class BaseAttentionExtractor(ABC):
    """Abstract base class for model-specific attention extractors.

    All VLM attention extractors should inherit from this class and implement
    the required abstract methods. This ensures a consistent interface across
    different models (Qwen2.5-VL, Qwen3-VL, InternVL3, etc.).

    Attributes:
        model_name: Name/path of the model
        device: Device to run on ('cuda' or 'cpu')
        cache_dir: Directory for model cache
        sum_threshold: Minimum attention sum to consider
        entropy_threshold: Maximum entropy for focused attention
        model: The loaded model instance
        processor: The model's processor/tokenizer
    """

    # Subclasses should define these token IDs
    VISION_START_TOKEN_ID: int
    VISION_END_TOKEN_ID: int
    IMAGE_PAD_TOKEN_ID: int

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
    ):
        """Initialize the attention extractor.

        Args:
            model_name: Name or path of the model to load
            device: Device to run the model on
            cache_dir: Directory for caching model files
            sum_threshold: Minimum attention sum threshold
            entropy_threshold: Maximum entropy threshold for focused attention
        """
        self.model_name = model_name
        self.device = device
        # Use provided cache_dir, or HF_HUB_CACHE env var, or let HuggingFace use default
        # Expand ~ to user's home directory if present
        _cache = cache_dir or os.environ.get("HF_HUB_CACHE")
        self.cache_dir = os.path.expanduser(_cache) if _cache else None
        self.sum_threshold = sum_threshold
        self.entropy_threshold = entropy_threshold

        self.model = None
        self.processor = None
        self.hooks: List[Any] = []

    @abstractmethod
    def setup_model(self) -> None:
        """Load and configure the model and processor.

        Must set self.model and self.processor.
        Should use attn_implementation="eager" for attention extraction.
        """
        pass

    @abstractmethod
    def setup_attention_hooks(self) -> None:
        """Set up hooks to capture attention weights during forward pass.

        Some models require forward hooks instead of output_attentions.
        """
        pass

    def clear_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    @abstractmethod
    def extract_attention(
        self, inputs: Dict[str, torch.Tensor], max_new_tokens: int = 128
    ) -> Dict[str, Any]:
        """Extract attention weights during generation.

        Args:
            inputs: Prepared model inputs
            max_new_tokens: Maximum tokens to generate

        Returns:
            Dictionary containing:
                - attentions: List of attention tensors per generated token
                - generated_text: Generated text string
                - generated_tokens: List of token strings
                - generated_ids: List of token IDs
        """
        pass

    @abstractmethod
    def get_image_token_info(self, input_ids: torch.Tensor) -> Tuple[int, int]:
        """Get the range of image tokens in the input sequence.

        Args:
            input_ids: Input token IDs tensor

        Returns:
            Tuple of (start_index, end_index) for image tokens
        """
        pass

    @abstractmethod
    def analyze_token_attention(
        self,
        attentions: List[List[torch.Tensor]],
        token_idx: int,
        image_token_range: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        """Analyze attention from a specific generated token to image tokens.

        Args:
            attentions: Attention tensors from extraction
            token_idx: Index of the token to analyze
            image_token_range: Range of image tokens (start, end)

        Returns:
            List of layer results, each containing head analyses
        """
        pass

    def find_defect_tokens(
        self,
        generated_tokens: List[str],
        keywords: Optional[List[str]] = None,
    ) -> Dict[str, List[int]]:
        """Find positions of defect-related tokens in generated text.

        Args:
            generated_tokens: List of generated token strings
            keywords: Custom keywords to search for (uses defaults if None)

        Returns:
            Dictionary mapping keywords to list of token positions
        """
        if keywords is None:
            keywords = [
                "crack",
                "defect",
                "damage",
                "bent",
                "anomaly",
                "irregular",
                "broken",
                "flaw",
                "scratch",
                "dent",
                "hole",
                "missing",
                "deform",
                "contamination",
                "misalign",
                "defective",
            ]

        token_positions: Dict[str, List[int]] = {}
        for idx, token in enumerate(generated_tokens):
            token_lower = token.lower()
            for keyword in keywords:
                if keyword in token_lower:
                    if keyword not in token_positions:
                        token_positions[keyword] = []
                    token_positions[keyword].append(idx)

        return token_positions

    @property
    @abstractmethod
    def patch_size(self) -> int:
        """Return the patch size in pixels."""
        pass

    @property
    @abstractmethod
    def merge_size(self) -> int:
        """Return the merge size (patches merged into one token)."""
        pass

    @property
    def pixels_per_token(self) -> int:
        """Return the number of pixels per token."""
        return self.patch_size * self.merge_size


class BaseClassificationPipeline(ABC):
    """Abstract base class for classification-based anomaly detection pipelines.

    Classification pipelines use logit scores and confidence features
    rather than attention maps for anomaly detection.

    Attributes:
        model_name: Name/path of the model
        device: Device to run on
        temperature: Temperature for logit scaling
        model: The loaded model instance
        processor: The model's processor/tokenizer
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        temperature: float = 1.0,
    ):
        """Initialize the classification pipeline.

        Args:
            model_name: Name or path of the model
            device: Device to run on
            temperature: Temperature for logit scaling
        """
        self.model_name = model_name
        self.device = device
        self.temperature = temperature

        self.model = None
        self.processor = None

    @abstractmethod
    def setup_model(self) -> None:
        """Load and configure the model and processor.

        Classification pipelines can use flash_attention for efficiency.
        """
        pass

    @abstractmethod
    def extract_logits_and_features(
        self,
        image_path: str,
        prompt: str,
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        max_new_tokens: int = 32,
        system_prompt: str = "You are an expert anomaly detection analyst.",
        model_prompt_suffix: str = "Upon a close examination, the image shows sign of Anomaly type: **",
    ) -> Dict[str, Any]:
        """Extract logits and confidence features from an image.

        Args:
            image_path: Path to the image to analyze
            prompt: Prompt describing the anomaly detection task
            reference_image_path: Optional path to reference normal image
            keyword_to_token_ids: Mapping of defect keywords to token IDs
            max_new_tokens: Maximum tokens to generate
            system_prompt: System prompt for the model
            model_prompt_suffix: Suffix to guide generation

        Returns:
            Dictionary containing:
                - logits: Raw logit scores for each keyword
                - features: Confidence features (MSP, Energy, Logit_gap)
                - generated_text: Generated text response
                - raw_logits: Full logit tensor
        """
        pass

    def process_batch(
        self,
        image_paths: List[str],
        prompt: str,
        reference_image_path: Optional[str] = None,
        keyword_to_token_ids: Optional[Dict[str, List[int]]] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """Process a batch of images for classification.

        Args:
            image_paths: List of image paths to process
            prompt: Prompt for anomaly detection
            reference_image_path: Optional reference normal image
            keyword_to_token_ids: Mapping of keywords to token IDs
            **kwargs: Additional arguments for extract_logits_and_features

        Returns:
            List of result dictionaries for each image
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.extract_logits_and_features(
                    image_path=image_path,
                    prompt=prompt,
                    reference_image_path=reference_image_path,
                    keyword_to_token_ids=keyword_to_token_ids,
                    **kwargs,
                )
                result["image_path"] = image_path
                result["error"] = None
            except Exception as e:
                result = {
                    "image_path": image_path,
                    "error": str(e),
                    "logits": {},
                    "features": {},
                    "generated_text": "",
                }
            results.append(result)
        return results


class BaseAnomalyDetectionPipeline(ABC):
    """Abstract base class for complete anomaly detection pipelines.

    Combines attention extraction with token-to-pixel mapping and
    segmentation mask generation.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cuda",
        cache_dir: Optional[str] = None,
        sum_threshold: float = 0.1,
        entropy_threshold: float = 5.0,
        mask_threshold: float = 0.5,
    ):
        """Initialize the pipeline.

        Args:
            model_name: Name or path of the model
            device: Device to run on
            cache_dir: Directory for model cache
            sum_threshold: Minimum attention sum threshold
            entropy_threshold: Maximum entropy threshold
            mask_threshold: Threshold for binary mask generation
        """
        self.model_name = model_name
        self.device = device
        self.cache_dir = cache_dir
        self.sum_threshold = sum_threshold
        self.entropy_threshold = entropy_threshold
        self.mask_threshold = mask_threshold

        self.extractor: Optional[BaseAttentionExtractor] = None

    @abstractmethod
    def setup_extractor(self) -> None:
        """Initialize the model-specific attention extractor."""
        pass

    @abstractmethod
    def process_image(
        self,
        image_path: str,
        prompt: str,
        max_new_tokens: int = 128,
        analyze_attention: bool = True,
    ) -> Dict[str, Any]:
        """Process an image for anomaly detection with attention analysis.

        Args:
            image_path: Path to input image
            prompt: Text prompt for the model
            max_new_tokens: Maximum tokens to generate
            analyze_attention: Whether to analyze attention patterns

        Returns:
            Dictionary with results including:
                - image_path: Input image path
                - prompt: The prompt used
                - generated_text: Model's text response
                - generated_tokens: List of token strings
                - image_info: ImageInfo dataclass
                - token_mapping: List of TokenBox mappings
                - defect_token_positions: Dict of keyword -> positions
                - attention_analyses: Dict of attention analysis per keyword
                - segmentation_masks: Dict of binary masks per keyword
        """
        pass

    @abstractmethod
    def build_token_mapping(
        self,
        grid_info: Any,
        seq_start: int,
    ) -> Tuple[List[TokenBox], int, int]:
        """Build token-to-pixel mapping for the model.

        Args:
            grid_info: Model-specific grid information (e.g., grid_thw for Qwen)
            seq_start: Starting sequence index for image tokens

        Returns:
            Tuple of (token_boxes, num_rows, num_cols)
        """
        pass
