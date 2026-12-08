"""
VLMAD: Vision-Language Model Anomaly Detection

A comprehensive framework for industrial anomaly detection using Large Vision-Language Models (LVLMs).
"""

__version__ = "0.1.0"
__author__ = "VLMAD Team"
__email__ = "vlmad@example.com"

from . import models
from . import data
from . import utils
from . import evaluation
from . import visualization

__all__ = ["models", "data", "utils", "evaluation", "visualization"]