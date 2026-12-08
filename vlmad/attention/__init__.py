"""
Attention-based anomaly detection pipeline with multi-model support.

This module provides attention extraction and analysis functionality
for Vision-Language Model anomaly detection, supporting multiple VLM backends:

Supported Models:
- Qwen2.5-VL: 14x14 patches, 28px/token
- Qwen3-VL: 16x16 patches, 32px/token
- InternVL3: Dynamic tiles (448x448), 28px/token

Example Usage:
    # Using specific model pipelines
    from vlmad.attention import Qwen25VLAnomalyDetectionPipeline
    from vlmad.attention import Qwen3VLAnomalyDetectionPipeline
    from vlmad.attention import InternVL3AnomalyDetectionPipeline

    # Or use the factory function
    from vlmad.attention import get_pipeline

    pipeline = get_pipeline("qwen25vl", model_name="Qwen/Qwen2.5-VL-3B-Instruct")
    result = pipeline.process_image(image_path, prompt)
"""

# Base classes
from .base import (
    BaseAttentionExtractor,
    BaseAnomalyDetectionPipeline,
    BaseClassificationPipeline,
    AttentionAnalysisResult,
    ImageInfo,
    TokenBox,
    binarize_mask,
)

# Qwen2.5-VL
from .qwen25vl import (
    Qwen25VLAttentionExtractor,
    Qwen25VLAnomalyDetectionPipeline,
    Qwen25VLClassificationPipeline,
)

# Qwen3-VL
from .qwen3vl import (
    Qwen3VLAttentionExtractor,
    Qwen3VLAnomalyDetectionPipeline,
    Qwen3VLClassificationPipeline,
)

# InternVL3
from .internvl3 import (
    InternVL3AttentionExtractor,
    InternVL3AnomalyDetectionPipeline,
    InternVL3ClassificationPipeline,
)

# Model registry for factory pattern
MODEL_REGISTRY = {
    "qwen25vl": {
        "extractor": Qwen25VLAttentionExtractor,
        "pipeline": Qwen25VLAnomalyDetectionPipeline,
        "classification": Qwen25VLClassificationPipeline,
    },
    "qwen3vl": {
        "extractor": Qwen3VLAttentionExtractor,
        "pipeline": Qwen3VLAnomalyDetectionPipeline,
        "classification": Qwen3VLClassificationPipeline,
    },
    "internvl3": {
        "extractor": InternVL3AttentionExtractor,
        "pipeline": InternVL3AnomalyDetectionPipeline,
        "classification": InternVL3ClassificationPipeline,
    },
}


def get_pipeline(model_type: str, **kwargs):
    """Factory function to create pipeline by model type.

    Args:
        model_type: One of 'qwen25vl', 'qwen3vl', 'internvl3'
        **kwargs: Arguments passed to pipeline constructor

    Returns:
        Configured pipeline instance

    Raises:
        ValueError: If model_type is not supported
    """
    if model_type not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model type: {model_type}. Supported: {supported}")
    return MODEL_REGISTRY[model_type]["pipeline"](**kwargs)


def get_extractor(model_type: str, **kwargs):
    """Factory function to create attention extractor by model type.

    Args:
        model_type: One of 'qwen25vl', 'qwen3vl', 'internvl3'
        **kwargs: Arguments passed to extractor constructor

    Returns:
        Configured extractor instance
    """
    if model_type not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model type: {model_type}. Supported: {supported}")
    return MODEL_REGISTRY[model_type]["extractor"](**kwargs)


def get_classification_pipeline(model_type: str, **kwargs):
    """Factory function to create classification pipeline by model type.

    Args:
        model_type: One of 'qwen25vl', 'qwen3vl', 'internvl3'
        **kwargs: Arguments passed to pipeline constructor

    Returns:
        Configured classification pipeline instance
    """
    if model_type not in MODEL_REGISTRY:
        supported = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model type: {model_type}. Supported: {supported}")
    return MODEL_REGISTRY[model_type]["classification"](**kwargs)


__all__ = [
    # Base classes
    "BaseAttentionExtractor",
    "BaseAnomalyDetectionPipeline",
    "BaseClassificationPipeline",
    "AttentionAnalysisResult",
    "ImageInfo",
    "TokenBox",
    "binarize_mask",
    # Qwen2.5-VL
    "Qwen25VLAttentionExtractor",
    "Qwen25VLAnomalyDetectionPipeline",
    "Qwen25VLClassificationPipeline",
    # Qwen3-VL
    "Qwen3VLAttentionExtractor",
    "Qwen3VLAnomalyDetectionPipeline",
    "Qwen3VLClassificationPipeline",
    # InternVL3
    "InternVL3AttentionExtractor",
    "InternVL3AnomalyDetectionPipeline",
    "InternVL3ClassificationPipeline",
    # Factory functions
    "get_pipeline",
    "get_extractor",
    "get_classification_pipeline",
    # Registry
    "MODEL_REGISTRY",
]
