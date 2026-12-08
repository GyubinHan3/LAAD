"""Model utility functions for VLMAD."""

import os
import logging
from typing import Dict, Any, Optional, Tuple
import torch
from transformers import AutoModel, AutoProcessor, AutoTokenizer

logger = logging.getLogger(__name__)


def get_model_and_processor(
    model_name: str,
    model_type: str = "auto",
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    use_flash_attention: bool = False,
    cache_dir: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Load model and processor with proper configuration.
    
    Args:
        model_name: Model name or path
        model_type: Model type (auto, qwen, llava, internvl)
        device: Device to load model to
        dtype: Model data type
        use_flash_attention: Whether to use flash attention
        cache_dir: Cache directory for models
        
    Returns:
        Tuple of (model, processor)
    """
    # Set cache directory
    if cache_dir is None:
        cache_dir = os.environ.get('HF_HUB_CACHE', None)
    
    # Model loading kwargs
    model_kwargs = {
        "torch_dtype": dtype,
        "device_map": device if device != "cpu" else None,
        "cache_dir": cache_dir,
    }
    
    # Add attention implementation
    if not use_flash_attention:
        model_kwargs["attn_implementation"] = "eager"
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        model_name,
        cache_dir=cache_dir
    )
    
    # Load model based on type
    if model_type == "qwen" or "qwen" in model_name.lower():
        try:
            from transformers import Qwen2VLForConditionalGeneration
            model = Qwen2VLForConditionalGeneration.from_pretrained(
                model_name,
                **model_kwargs
            )
        except ImportError:
            # Fallback to AutoModel
            from transformers import AutoModelForVision2Seq
            model = AutoModelForVision2Seq.from_pretrained(
                model_name,
                **model_kwargs
            )
    elif model_type == "llava" or "llava" in model_name.lower():
        from transformers import LlavaForConditionalGeneration
        model = LlavaForConditionalGeneration.from_pretrained(
            model_name,
            **model_kwargs
        )
    else:
        # Auto detect
        model = AutoModel.from_pretrained(
            model_name,
            **model_kwargs
        )
    
    logger.info(f"Loaded model: {type(model).__name__}")
    
    return model, processor


def setup_attention_hooks(
    model: torch.nn.Module,
    attention_storage: list,
    layer_patterns: Optional[list] = None,
) -> list:
    """
    Setup attention hooks on model.
    
    Args:
        model: Model to hook
        attention_storage: List to store attention weights
        layer_patterns: Layer name patterns to hook (None = all attention layers)
        
    Returns:
        List of hooks
    """
    hooks = []
    
    def make_hook(name):
        def hook(module, inputs, output):
            # Handle different output formats
            if isinstance(output, tuple) and len(output) > 1:
                if output[1] is not None:  # Attention weights
                    attention_storage.append({
                        'layer': name,
                        'attention': output[1].detach().cpu()
                    })
            elif hasattr(output, 'attentions'):
                if output.attentions is not None:
                    attention_storage.append({
                        'layer': name,
                        'attention': output.attentions.detach().cpu()
                    })
        return hook
    
    # Default patterns
    if layer_patterns is None:
        layer_patterns = ['attention', 'attn', 'self_attn']
    
    # Register hooks
    for name, module in model.named_modules():
        if any(pattern in name.lower() for pattern in layer_patterns):
            if hasattr(module, 'register_forward_hook'):
                hook = module.register_forward_hook(make_hook(name))
                hooks.append(hook)
                logger.debug(f"Registered hook on: {name}")
    
    logger.info(f"Registered {len(hooks)} attention hooks")
    
    return hooks


def remove_hooks(hooks: list) -> None:
    """
    Remove registered hooks.
    
    Args:
        hooks: List of hooks to remove
    """
    for hook in hooks:
        hook.remove()


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get model configuration.
    
    Args:
        model_name: Model name
        
    Returns:
        Configuration dictionary
    """
    from transformers import AutoConfig
    
    config = AutoConfig.from_pretrained(model_name)
    
    return {
        'model_type': config.model_type,
        'hidden_size': getattr(config, 'hidden_size', None),
        'num_hidden_layers': getattr(config, 'num_hidden_layers', None),
        'num_attention_heads': getattr(config, 'num_attention_heads', None),
        'vocab_size': getattr(config, 'vocab_size', None),
        'max_position_embeddings': getattr(config, 'max_position_embeddings', None),
    }


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params,
    }