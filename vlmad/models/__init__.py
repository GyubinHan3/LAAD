"""Model architectures and implementations for VLMAD."""

# Import base classes
from .base import BaseAnomalyDetector

# Import specific detectors (with fallbacks for missing implementations)
try:
    from .attention_extractor import AttentionExtractor
except ImportError:
    AttentionExtractor = None

try:
    from .qwen_detector_fixed import Qwen25VLAnomalyDetector
except ImportError:
    try:
        from .qwen_detector import Qwen25VLAnomalyDetector
    except ImportError:
        Qwen25VLAnomalyDetector = None

try:
    from .llava_detector import LlavaAnomalyDetector
except ImportError:
    LlavaAnomalyDetector = None

try:
    from .internvl_detector import InternVLAnomalyDetector
except ImportError:
    InternVLAnomalyDetector = None

# Build __all__ dynamically based on what's available
__all__ = ["BaseAnomalyDetector"]

if AttentionExtractor is not None:
    __all__.append("AttentionExtractor")
    
if Qwen25VLAnomalyDetector is not None:
    __all__.append("Qwen25VLAnomalyDetector")
    
if LlavaAnomalyDetector is not None:
    __all__.append("LlavaAnomalyDetector")
    
if InternVLAnomalyDetector is not None:
    __all__.append("InternVLAnomalyDetector")