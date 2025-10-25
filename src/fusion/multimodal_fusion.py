"""
Multimodal Fusion Framework

Implements the main fusion framework with confidence-weighted integration
for multimodal biomedical sensor data.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Union
from dataclasses import dataclass
import logging

from ..sqa.signal_quality_assessment import SQAProcessor, QualityMetrics
from .kalman_fusion import KalmanFusion
from .deep_learning_fusion import DeepLearningFusion
from .confidence_weighting import ConfidenceWeighting

logger = logging.getLogger(__name__)


@dataclass
class FusionResult:
    """Container for fusion results."""
    fused_signal: np.ndarray
    confidence_scores: Dict[str, float]
    overall_confidence: float
    quality_metrics: Dict[str, QualityMetrics]
    fusion_weights: Dict[str, float]
    timestamp: float


class MultimodalFusionFramework:
    """
    Main Multimodal Fusion Framework
    
    Implements a hierarchical fusion approach with:
    - Real-time signal quality assessment
    - Confidence-weighted integration
    - Multiple fusion strategies (Kalman, Deep Learning, Transformer)
    - Clinical translation capabilities
    """
    
    def __init__(
        self,
        fusion_strategy: str = "transformer",
        confidence_threshold: float = 0.5,
        device: str = "cpu"
    ):
        """
        Initialize the fusion framework.
        
        Args:
            fusion_strategy: Fusion strategy ('kalman', 'deep_learning', 'transformer')
            confidence_threshold: Minimum confidence threshold for fusion
            device: Device for computation ('cpu' or 'cuda')
        """
        self.fusion_strategy = fusion_strategy
        self.confidence_threshold = confidence_threshold
        self.device = device
        
        # Initialize components
        self.sqa_processor = SQAProcessor()
        self.confidence_weighting = ConfidenceWeighting()
        
        # Initialize fusion modules based on strategy
        if fusion_strategy == "kalman":
            self.fusion_module = KalmanFusion()
        elif fusion_strategy == "deep_learning":
            self.fusion_module = DeepLearningFusion(device=device)
        elif fusion_strategy == "transformer":
            from ..transformer.transformer_fusion import TransformerFusion
            self.fusion_module = TransformerFusion(device=device)
        else:
            raise ValueError(f"Unknown fusion strategy: {fusion_strategy}")
        
        logger.info(f"Initialized MultimodalFusionFramework with {fusion_strategy} strategy")
    
    def synchronize_signals(
        self, 
        signals: Dict[str, np.ndarray], 
        sampling_rates: Dict[str, float]
    ) -> Dict[str, np.ndarray]:
        """
        Synchronize multimodal signals using cross-correlation.
        
        Args:
            signals: Dictionary of signal data by sensor name
            sampling_rates: Dictionary of sampling rates by sensor name
            
        Returns:
            Dictionary of synchronized signals
        """
        synchronized_signals = {}
        reference_sensor = list(signals.keys())[0]
        reference_signal = signals[reference_sensor]
        reference_rate = sampling_rates[reference_sensor]
        
        # Use reference signal as baseline
        synchronized_signals[reference_sensor] = reference_signal
        
        for sensor_name, signal_data in signals.items():
            if sensor_name == reference_sensor:
                continue
                
            sampling_rate = sampling_rates[sensor_name]
            
            # Resample to match reference sampling rate
            if sampling_rate != reference_rate:
                from scipy import signal
                num_samples = int(len(signal_data) * reference_rate / sampling_rate)
                signal_data = signal.resample(signal_data, num_samples)
            
            # Cross-correlation alignment
            correlation = np.correlate(reference_signal, signal_data, mode='full')
            lag = np.argmax(correlation) - len(signal_data) + 1
            
            # Apply time shift
            if lag > 0:
                signal_data = np.pad(signal_data, (lag, 0), mode='constant')
            elif lag < 0:
                signal_data = signal_data[-lag:]
            
            # Ensure same length as reference
            min_length = min(len(reference_signal), len(signal_data))
            signal_data = signal_data[:min_length]
            
            synchronized_signals[sensor_name] = signal_data
        
        return synchronized_signals
    
    def calculate_fusion_weights(
        self, 
        quality_metrics: Dict[str, QualityMetrics]
    ) -> Dict[str, float]:
        """
        Calculate fusion weights based on confidence scores.
        
        Args:
            quality_metrics: Dictionary of quality metrics by sensor
            
        Returns:
            Dictionary of fusion weights by sensor
        """
        confidence_scores = {
            sensor: metrics.confidence_score 
            for sensor, metrics in quality_metrics.items()
        }
        
        # Normalize confidence scores to get weights
        total_confidence = sum(confidence_scores.values())
        
        if total_confidence == 0:
            # Equal weights if no confidence
            num_sensors = len(confidence_scores)
            return {sensor: 1.0 / num_sensors for sensor in confidence_scores.keys()}
        
        weights = {
            sensor: confidence / total_confidence 
            for sensor, confidence in confidence_scores.items()
        }
        
        return weights
    
    def fuse_signals(
        self, 
        signals: Dict[str, np.ndarray],
        sampling_rates: Dict[str, float],
        timestamp: float = None
    ) -> FusionResult:
        """
        Main fusion method for multimodal signals.
        
        Args:
            signals: Dictionary of signal data by sensor name
            sampling_rates: Dictionary of sampling rates by sensor name
            timestamp: Timestamp for the fusion
            
        Returns:
            FusionResult object with fused signal and metadata
        """
        if timestamp is None:
            timestamp = 0.0
        
        logger.info(f"Starting fusion of {len(signals)} signals")
        
        # Step 1: Signal Quality Assessment
        quality_metrics = self.sqa_processor.process_multimodal_signals(
            signals, sampling_rates
        )
        
        # Step 2: Synchronize signals
        synchronized_signals = self.synchronize_signals(signals, sampling_rates)
        
        # Step 3: Calculate fusion weights
        fusion_weights = self.calculate_fusion_weights(quality_metrics)
        
        # Step 4: Apply confidence weighting
        weighted_signals = self.confidence_weighting.apply_weights(
            synchronized_signals, fusion_weights
        )
        
        # Step 5: Perform fusion based on strategy
        if self.fusion_strategy == "kalman":
            fused_signal = self.fusion_module.fuse(weighted_signals)
        elif self.fusion_strategy in ["deep_learning", "transformer"]:
            # Convert to tensors for deep learning methods
            signal_tensors = {
                sensor: torch.tensor(signal_data, dtype=torch.float32, device=self.device)
                for sensor, signal_data in weighted_signals.items()
            }
            fused_signal = self.fusion_module.fuse(signal_tensors)
            fused_signal = fused_signal.cpu().numpy()
        else:
            # Fallback to simple weighted average
            fused_signal = np.zeros_like(list(weighted_signals.values())[0])
            for sensor, signal_data in weighted_signals.items():
                weight = fusion_weights[sensor]
                fused_signal += weight * signal_data
        
        # Step 6: Calculate overall confidence
        overall_confidence = np.mean([
            metrics.confidence_score for metrics in quality_metrics.values()
        ])
        
        # Extract confidence scores
        confidence_scores = {
            sensor: metrics.confidence_score 
            for sensor, metrics in quality_metrics.items()
        }
        
        logger.info(f"Fusion completed. Overall confidence: {overall_confidence:.3f}")
        
        return FusionResult(
            fused_signal=fused_signal,
            confidence_scores=confidence_scores,
            overall_confidence=overall_confidence,
            quality_metrics=quality_metrics,
            fusion_weights=fusion_weights,
            timestamp=timestamp
        )
    
    def process_stream(
        self, 
        signal_streams: Dict[str, List[np.ndarray]],
        sampling_rates: Dict[str, float],
        window_size: int = 1000
    ) -> List[FusionResult]:
        """
        Process streaming multimodal signals.
        
        Args:
            signal_streams: Dictionary of signal streams by sensor
            sampling_rates: Dictionary of sampling rates by sensor
            window_size: Window size for processing
            
        Returns:
            List of FusionResult objects
        """
        results = []
        
        # Determine the minimum length across all streams
        min_length = min(len(stream) for stream in signal_streams.values())
        
        # Process in windows
        for start_idx in range(0, min_length, window_size):
            end_idx = min(start_idx + window_size, min_length)
            
            # Extract window from each stream
            window_signals = {
                sensor: stream[start_idx:end_idx] 
                for sensor, stream in signal_streams.items()
            }
            
            # Fuse the window
            result = self.fuse_signals(window_signals, sampling_rates, timestamp=start_idx)
            results.append(result)
        
        return results
    
    def get_fusion_statistics(self, results: List[FusionResult]) -> Dict[str, float]:
        """
        Calculate fusion statistics from a list of results.
        
        Args:
            results: List of FusionResult objects
            
        Returns:
            Dictionary of fusion statistics
        """
        if not results:
            return {}
        
        confidences = [result.overall_confidence for result in results]
        
        statistics = {
            "mean_confidence": np.mean(confidences),
            "std_confidence": np.std(confidences),
            "min_confidence": np.min(confidences),
            "max_confidence": np.max(confidences),
            "num_fusions": len(results),
            "high_quality_ratio": np.mean([c > 0.8 for c in confidences])
        }
        
        return statistics
