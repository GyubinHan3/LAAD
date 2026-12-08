"""Base attention extraction utilities."""

import torch
import torch.nn as nn
from typing import List, Dict, Any, Optional


class AttentionExtractor:
    """Extract attention weights from transformer models."""
    
    def __init__(self):
        self.attention_weights = []
        self.hooks = []
        
    def register_hooks(self, model: nn.Module, layer_names: Optional[List[str]] = None):
        """
        Register forward hooks on attention layers.
        
        Args:
            model: The model to extract attention from
            layer_names: Specific layer names to hook (None = all attention layers)
        """
        self.clear_hooks()
        
        def make_hook(name):
            def hook(module, input, output):
                # Handle different output formats
                if isinstance(output, tuple) and len(output) > 1:
                    if output[1] is not None:  # Attention weights
                        self.attention_weights.append({
                            'layer': name,
                            'attention': output[1].detach().cpu()
                        })
                elif hasattr(output, 'attentions'):
                    if output.attentions is not None:
                        self.attention_weights.append({
                            'layer': name,
                            'attention': output.attentions.detach().cpu()
                        })
            return hook
        
        # Register hooks
        for name, module in model.named_modules():
            if layer_names is None:
                # Hook all attention layers
                if any(key in name.lower() for key in ['attention', 'attn', 'self_attn']):
                    if hasattr(module, 'register_forward_hook'):
                        hook = module.register_forward_hook(make_hook(name))
                        self.hooks.append(hook)
            else:
                # Hook specific layers
                if name in layer_names:
                    if hasattr(module, 'register_forward_hook'):
                        hook = module.register_forward_hook(make_hook(name))
                        self.hooks.append(hook)
    
    def clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.attention_weights = []
    
    def extract(self) -> List[Dict[str, Any]]:
        """
        Extract collected attention weights.
        
        Returns:
            List of attention weight dictionaries
        """
        return self.attention_weights
    
    def reset(self):
        """Reset collected attention weights."""
        self.attention_weights = []