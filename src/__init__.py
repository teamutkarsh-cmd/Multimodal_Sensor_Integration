"""
Multimodal Biomedical Sensor Fusion Framework

An intelligent, end-to-end framework for multimodal biomedical sensor fusion
designed to address the "imprecision dilemma" in modern clinical practice.
"""

__version__ = "1.0.0"
__author__ = "Anonymous Authors"
__email__ = "anonymous@example.com"

from .sqa.signal_quality_assessment import SQAProcessor
from .fusion.multimodal_fusion import MultimodalFusionFramework
from .transformer.transformer_fusion import TransformerFusion

__all__ = [
    "SQAProcessor",
    "MultimodalFusionFramework", 
    "TransformerFusion",
]
