"""
Signal Quality Assessment (SQA) Module

This module provides real-time signal quality assessment capabilities including:
- Dynamic SNR estimation
- Artifact detection and mitigation
- Baseline correction and temporal synchronization
"""

from .signal_quality_assessment import SQAProcessor
from .artifact_detection import ArtifactDetector
from .baseline_correction import BaselineCorrector

__all__ = [
    "SQAProcessor",
    "ArtifactDetector", 
    "BaselineCorrector",
]
