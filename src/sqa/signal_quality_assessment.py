"""
Signal Quality Assessment (SQA) Processor

Implements real-time signal quality assessment with dynamic SNR estimation,
artifact detection, and confidence scoring for multimodal sensor fusion.
"""

import numpy as np
import scipy.signal as signal
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class QualityMetrics:
    """Container for signal quality metrics."""
    snr_db: float
    confidence_score: float
    quality_level: str
    artifact_flags: Dict[str, bool]
    timestamp: float


class SQAProcessor:
    """
    Signal Quality Assessment Processor
    
    Provides real-time signal quality assessment with:
    - Dynamic SNR estimation
    - Artifact detection and flagging
    - Confidence score calculation
    - Quality level classification
    """
    
    def __init__(
        self,
        window_size: float = 1.0,
        snr_thresholds: Dict[str, float] = None,
        artifact_threshold: float = 0.1,
        scaling_parameter: float = 0.5
    ):
        """
        Initialize SQA processor.
        
        Args:
            window_size: Sliding window size in seconds
            snr_thresholds: SNR thresholds for quality levels
            artifact_threshold: Threshold for artifact detection
            scaling_parameter: Scaling parameter for confidence calculation
        """
        self.window_size = window_size
        self.snr_thresholds = snr_thresholds or {
            "Q1": 18.0,  # High quality
            "Q2": 10.0,  # Medium quality  
            "Q3": 5.0    # Low quality
        }
        self.artifact_threshold = artifact_threshold
        self.alpha = scaling_parameter
        
        # Quality flags
        self.quality_flags = {
            "electrode_detached": False,
            "impulse_noise": False,
            "gaussian_noise": False,
            "fiducial_error": False
        }
    
    def calculate_snr(self, signal_data: np.ndarray, sampling_rate: float) -> float:
        """
        Calculate Signal-to-Noise Ratio in dB.
        
        Args:
            signal_data: Input signal data
            sampling_rate: Sampling rate in Hz
            
        Returns:
            SNR in dB
        """
        window_samples = int(self.window_size * sampling_rate)
        
        if len(signal_data) < window_samples:
            return 0.0
        
        # Extract window
        window_data = signal_data[-window_samples:]
        
        # Calculate signal power
        signal_power = np.mean(window_data ** 2)
        
        # Estimate noise power using median absolute deviation
        noise_power = np.median(np.abs(window_data)) ** 2 * 0.6745
        
        # Avoid division by zero
        if noise_power == 0:
            return float('inf')
        
        # Calculate SNR in dB
        snr_db = 10 * np.log10(signal_power / noise_power)
        
        return snr_db
    
    def detect_artifacts(self, signal_data: np.ndarray, sampling_rate: float) -> Dict[str, bool]:
        """
        Detect various types of artifacts in the signal.
        
        Args:
            signal_data: Input signal data
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of artifact flags
        """
        flags = {
            "electrode_detached": False,
            "impulse_noise": False, 
            "gaussian_noise": False,
            "fiducial_error": False
        }
        
        # Check for electrode detachment (flatline or very low amplitude)
        if np.std(signal_data) < 0.01:
            flags["electrode_detached"] = True
        
        # Check for impulse noise using rolling statistics
        window_samples = int(0.1 * sampling_rate)  # 100ms window
        if len(signal_data) >= window_samples:
            rolling_std = np.array([
                np.std(signal_data[i:i+window_samples]) 
                for i in range(len(signal_data) - window_samples + 1)
            ])
            
            # Detect sudden spikes in standard deviation
            if np.max(rolling_std) > 3 * np.mean(rolling_std):
                flags["impulse_noise"] = True
        
        # Check for high-frequency artifacts (EMG contamination)
        if sampling_rate > 100:  # Only for high-frequency signals
            freqs, psd = signal.welch(signal_data, fs=sampling_rate, nperseg=min(256, len(signal_data)//4))
            high_freq_power = np.sum(psd[freqs > 30])
            low_freq_power = np.sum(psd[freqs <= 30])
            
            if high_freq_power / (low_freq_power + 1e-10) > self.artifact_threshold:
                flags["gaussian_noise"] = True
        
        return flags
    
    def calculate_confidence_score(self, snr_db: float, artifact_flags: Dict[str, bool]) -> float:
        """
        Calculate confidence score based on SNR and artifact flags.
        
        Args:
            snr_db: Signal-to-noise ratio in dB
            artifact_flags: Dictionary of artifact flags
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from SNR
        snr_threshold = self.snr_thresholds["Q2"]  # Use medium quality threshold
        confidence = 1 / (1 + np.exp(-self.alpha * (snr_db - snr_threshold)))
        
        # Apply artifact penalties
        artifact_penalty = 0.0
        for flag, detected in artifact_flags.items():
            if detected:
                if flag == "electrode_detached":
                    artifact_penalty += 0.5
                elif flag == "impulse_noise":
                    artifact_penalty += 0.3
                elif flag == "gaussian_noise":
                    artifact_penalty += 0.2
                elif flag == "fiducial_error":
                    artifact_penalty += 0.4
        
        # Apply penalty
        confidence *= (1 - artifact_penalty)
        
        # Ensure confidence is between 0 and 1
        return max(0.0, min(1.0, confidence))
    
    def classify_quality_level(self, snr_db: float, artifact_flags: Dict[str, bool]) -> str:
        """
        Classify signal quality level based on SNR and artifacts.
        
        Args:
            snr_db: Signal-to-noise ratio in dB
            artifact_flags: Dictionary of artifact flags
            
        Returns:
            Quality level string (Q1, Q2, Q3, or Unusable)
        """
        # Check for severe artifacts
        severe_artifacts = artifact_flags.get("electrode_detached", False)
        if severe_artifacts:
            return "Unusable"
        
        # Classify based on SNR thresholds
        if snr_db >= self.snr_thresholds["Q1"]:
            return "Q1"  # High quality
        elif snr_db >= self.snr_thresholds["Q2"]:
            return "Q2"  # Medium quality
        elif snr_db >= self.snr_thresholds["Q3"]:
            return "Q3"  # Low quality
        else:
            return "Unusable"
    
    def process_signal(
        self, 
        signal_data: np.ndarray, 
        sampling_rate: float,
        timestamp: float = None
    ) -> QualityMetrics:
        """
        Process signal and return comprehensive quality metrics.
        
        Args:
            signal_data: Input signal data
            sampling_rate: Sampling rate in Hz
            timestamp: Timestamp for the signal
            
        Returns:
            QualityMetrics object with all quality information
        """
        if timestamp is None:
            timestamp = 0.0
        
        # Calculate SNR
        snr_db = self.calculate_snr(signal_data, sampling_rate)
        
        # Detect artifacts
        artifact_flags = self.detect_artifacts(signal_data, sampling_rate)
        
        # Calculate confidence score
        confidence_score = self.calculate_confidence_score(snr_db, artifact_flags)
        
        # Classify quality level
        quality_level = self.classify_quality_level(snr_db, artifact_flags)
        
        return QualityMetrics(
            snr_db=snr_db,
            confidence_score=confidence_score,
            quality_level=quality_level,
            artifact_flags=artifact_flags,
            timestamp=timestamp
        )
    
    def process_multimodal_signals(
        self, 
        signals: Dict[str, np.ndarray], 
        sampling_rates: Dict[str, float]
    ) -> Dict[str, QualityMetrics]:
        """
        Process multiple sensor signals simultaneously.
        
        Args:
            signals: Dictionary of signal data by sensor name
            sampling_rates: Dictionary of sampling rates by sensor name
            
        Returns:
            Dictionary of QualityMetrics by sensor name
        """
        results = {}
        
        for sensor_name, signal_data in signals.items():
            sampling_rate = sampling_rates.get(sensor_name, 250.0)  # Default 250 Hz
            
            try:
                metrics = self.process_signal(signal_data, sampling_rate)
                results[sensor_name] = metrics
                
                logger.debug(f"Processed {sensor_name}: SNR={metrics.snr_db:.2f}dB, "
                           f"Confidence={metrics.confidence_score:.3f}, "
                           f"Quality={metrics.quality_level}")
                
            except Exception as e:
                logger.error(f"Error processing {sensor_name}: {e}")
                # Return default metrics for failed processing
                results[sensor_name] = QualityMetrics(
                    snr_db=0.0,
                    confidence_score=0.0,
                    quality_level="Unusable",
                    artifact_flags={"processing_error": True},
                    timestamp=0.0
                )
        
        return results
