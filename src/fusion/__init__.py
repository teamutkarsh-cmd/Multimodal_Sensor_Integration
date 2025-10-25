"""
Multimodal Fusion Module

This module provides confidence-weighted fusion capabilities including:
- Classical probabilistic fusion (Kalman filters)
- Deep learning-based fusion
- Transformer-based multimodal fusion
- Confidence-weighted integration mechanisms
"""

from .multimodal_fusion import MultimodalFusionFramework
from .kalman_fusion import KalmanFusion
from .deep_learning_fusion import DeepLearningFusion
from .confidence_weighting import ConfidenceWeighting

__all__ = [
    "MultimodalFusionFramework",
    "KalmanFusion",
    "DeepLearningFusion", 
    "ConfidenceWeighting",
]
