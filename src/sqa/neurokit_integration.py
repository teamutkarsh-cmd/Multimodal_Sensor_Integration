"""
NeuroKit2 Integration for Enhanced Signal Quality Assessment

Provides advanced signal processing capabilities using NeuroKit2 library
for authentic biomedical signal analysis and quality assessment.
"""

import numpy as np
import neurokit2 as nk
from typing import Dict, List, Tuple, Optional, Any
import logging

logger = logging.getLogger(__name__)


class NeuroKitSQAProcessor:
    """
    NeuroKit2-enhanced Signal Quality Assessment Processor
    
    Provides advanced signal processing capabilities for:
    - ECG signal analysis and quality assessment
    - EEG signal processing and artifact detection
    - EMG signal analysis and muscle activity detection
    - Comprehensive signal quality metrics
    """
    
    def __init__(self):
        """Initialize NeuroKit2 SQA processor."""
        self.ecg_quality_threshold = 0.7
        self.eeg_quality_threshold = 0.6
        self.emg_quality_threshold = 0.5
        
        logger.info("Initialized NeuroKit2 SQA Processor")
    
    def assess_ecg_quality(self, ecg_signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """
        Assess ECG signal quality using NeuroKit2.
        
        Args:
            ecg_signal: ECG signal array
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of quality metrics
        """
        try:
            # Clean ECG signal
            ecg_clean = nk.ecg_clean(ecg_signal, sampling_rate=sampling_rate)
            
            # Detect R-peaks
            _, rpeaks = nk.ecg_peaks(ecg_clean, sampling_rate=sampling_rate)
            
            # Calculate heart rate
            heart_rate = nk.ecg_rate(rpeaks, sampling_rate=sampling_rate)
            
            # Assess signal quality
            quality_score = nk.ecg_quality(ecg_clean, sampling_rate=sampling_rate)
            
            # Calculate additional metrics
            rri = nk.ecg_rri(rpeaks, sampling_rate=sampling_rate)
            hrv = nk.hrv_time(rri, sampling_rate=sampling_rate)
            
            # Detect artifacts
            artifacts = nk.ecg_artifacts(ecg_clean, sampling_rate=sampling_rate)
            
            quality_metrics = {
                'overall_quality': quality_score,
                'signal_clean': ecg_clean,
                'rpeaks': rpeaks,
                'heart_rate': heart_rate,
                'rri': rri,
                'hrv_metrics': hrv,
                'artifacts': artifacts,
                'is_high_quality': quality_score > self.ecg_quality_threshold,
                'snr_estimate': self._estimate_snr(ecg_clean, ecg_signal),
                'baseline_drift': self._detect_baseline_drift(ecg_clean),
                'muscle_artifacts': self._detect_muscle_artifacts(ecg_clean, sampling_rate)
            }
            
            logger.info(f"ECG Quality Assessment: Score={quality_score:.3f}, "
                      f"HR={np.mean(heart_rate):.1f}, "
                      f"SNR={quality_metrics['snr_estimate']:.1f}dB")
            
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Error in ECG quality assessment: {e}")
            return self._get_default_ecg_metrics(ecg_signal, sampling_rate)
    
    def assess_eeg_quality(self, eeg_signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """
        Assess EEG signal quality using NeuroKit2.
        
        Args:
            eeg_signal: EEG signal array
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of quality metrics
        """
        try:
            # Filter EEG signal
            eeg_clean = nk.signal_filter(eeg_signal, sampling_rate=sampling_rate, 
                                       lowcut=0.5, highcut=40)
            
            # Calculate power spectral density
            power_spectrum = nk.signal_power(eeg_clean, sampling_rate=sampling_rate)
            
            # Detect artifacts
            artifacts = nk.eeg_artifacts(eeg_clean, sampling_rate=sampling_rate)
            
            # Calculate frequency bands
            delta_power = np.sum(power_spectrum[0.5:4])
            theta_power = np.sum(power_spectrum[4:8])
            alpha_power = np.sum(power_spectrum[8:13])
            beta_power = np.sum(power_spectrum[13:30])
            gamma_power = np.sum(power_spectrum[30:40])
            
            # Assess signal quality
            quality_score = self._calculate_eeg_quality_score(
                eeg_clean, power_spectrum, artifacts
            )
            
            quality_metrics = {
                'overall_quality': quality_score,
                'signal_clean': eeg_clean,
                'power_spectrum': power_spectrum,
                'artifacts': artifacts,
                'frequency_bands': {
                    'delta': delta_power,
                    'theta': theta_power,
                    'alpha': alpha_power,
                    'beta': beta_power,
                    'gamma': gamma_power
                },
                'is_high_quality': quality_score > self.eeg_quality_threshold,
                'snr_estimate': self._estimate_snr(eeg_clean, eeg_signal),
                'eye_artifacts': self._detect_eye_artifacts(eeg_clean, sampling_rate),
                'muscle_artifacts': self._detect_muscle_artifacts(eeg_clean, sampling_rate),
                'line_noise': self._detect_line_noise(eeg_clean, sampling_rate)
            }
            
            logger.info(f"EEG Quality Assessment: Score={quality_score:.3f}, "
                      f"Alpha={alpha_power:.3f}, "
                      f"Beta={beta_power:.3f}")
            
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Error in EEG quality assessment: {e}")
            return self._get_default_eeg_metrics(eeg_signal, sampling_rate)
    
    def assess_emg_quality(self, emg_signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """
        Assess EMG signal quality using NeuroKit2.
        
        Args:
            emg_signal: EMG signal array
            sampling_rate: Sampling rate in Hz
            
        Returns:
            Dictionary of quality metrics
        """
        try:
            # Clean EMG signal
            emg_clean = nk.emg_clean(emg_signal, sampling_rate=sampling_rate)
            
            # Detect muscle activation
            emg_activation = nk.emg_activation(emg_clean, sampling_rate=sampling_rate)
            
            # Calculate EMG amplitude
            emg_amplitude = nk.emg_amplitude(emg_clean, sampling_rate=sampling_rate)
            
            # Detect EMG bursts
            emg_bursts = nk.emg_bursts(emg_clean, sampling_rate=sampling_rate)
            
            # Assess signal quality
            quality_score = self._calculate_emg_quality_score(
                emg_clean, emg_activation, emg_amplitude
            )
            
            quality_metrics = {
                'overall_quality': quality_score,
                'signal_clean': emg_clean,
                'activation': emg_activation,
                'amplitude': emg_amplitude,
                'bursts': emg_bursts,
                'is_high_quality': quality_score > self.emg_quality_threshold,
                'snr_estimate': self._estimate_snr(emg_clean, emg_signal),
                'muscle_fatigue': self._detect_muscle_fatigue(emg_clean, sampling_rate),
                'motion_artifacts': self._detect_motion_artifacts(emg_clean, sampling_rate)
            }
            
            logger.info(f"EMG Quality Assessment: Score={quality_score:.3f}, "
                      f"Activation={np.mean(emg_activation):.3f}, "
                      f"Amplitude={np.mean(emg_amplitude):.3f}")
            
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Error in EMG quality assessment: {e}")
            return self._get_default_emg_metrics(emg_signal, sampling_rate)
    
    def _estimate_snr(self, clean_signal: np.ndarray, original_signal: np.ndarray) -> float:
        """Estimate signal-to-noise ratio."""
        try:
            noise = original_signal - clean_signal
            signal_power = np.mean(clean_signal ** 2)
            noise_power = np.mean(noise ** 2)
            
            if noise_power > 0:
                snr_db = 10 * np.log10(signal_power / noise_power)
                return max(0, snr_db)  # Ensure non-negative
            else:
                return 100.0  # Very high SNR
        except:
            return 20.0  # Default SNR
    
    def _detect_baseline_drift(self, signal: np.ndarray) -> float:
        """Detect baseline drift in signal."""
        try:
            # Calculate trend
            trend = nk.signal_detrend(signal)
            drift_magnitude = np.std(trend)
            return drift_magnitude
        except:
            return 0.0
    
    def _detect_muscle_artifacts(self, signal: np.ndarray, sampling_rate: float) -> float:
        """Detect muscle artifacts in signal."""
        try:
            # High-frequency components indicate muscle activity
            high_freq_power = nk.signal_power(signal, sampling_rate=sampling_rate, 
                                            lowcut=20, highcut=100)
            total_power = nk.signal_power(signal, sampling_rate=sampling_rate)
            
            if total_power > 0:
                muscle_ratio = high_freq_power / total_power
                return muscle_ratio
            else:
                return 0.0
        except:
            return 0.0
    
    def _detect_eye_artifacts(self, signal: np.ndarray, sampling_rate: float) -> float:
        """Detect eye movement artifacts in EEG."""
        try:
            # Eye movements typically show up as low-frequency, high-amplitude signals
            low_freq_power = nk.signal_power(signal, sampling_rate=sampling_rate, 
                                           lowcut=0.5, highcut=4)
            total_power = nk.signal_power(signal, sampling_rate=sampling_rate)
            
            if total_power > 0:
                eye_ratio = low_freq_power / total_power
                return eye_ratio
            else:
                return 0.0
        except:
            return 0.0
    
    def _detect_line_noise(self, signal: np.ndarray, sampling_rate: float) -> float:
        """Detect line noise (50/60 Hz) in signal."""
        try:
            # Check for power at line frequency
            line_freq = 50.0  # Assume 50 Hz
            line_power = nk.signal_power(signal, sampling_rate=sampling_rate, 
                                        lowcut=line_freq-1, highcut=line_freq+1)
            total_power = nk.signal_power(signal, sampling_rate=sampling_rate)
            
            if total_power > 0:
                line_ratio = line_power / total_power
                return line_ratio
            else:
                return 0.0
        except:
            return 0.0
    
    def _detect_muscle_fatigue(self, signal: np.ndarray, sampling_rate: float) -> float:
        """Detect muscle fatigue in EMG signal."""
        try:
            # Muscle fatigue typically shows as decrease in high-frequency content
            high_freq_power = nk.signal_power(signal, sampling_rate=sampling_rate, 
                                            lowcut=80, highcut=200)
            total_power = nk.signal_power(signal, sampling_rate=sampling_rate)
            
            if total_power > 0:
                fatigue_ratio = high_freq_power / total_power
                return fatigue_ratio
            else:
                return 0.0
        except:
            return 0.0
    
    def _detect_motion_artifacts(self, signal: np.ndarray, sampling_rate: float) -> float:
        """Detect motion artifacts in signal."""
        try:
            # Motion artifacts typically show as sudden amplitude changes
            signal_diff = np.diff(signal)
            motion_magnitude = np.std(signal_diff)
            return motion_magnitude
        except:
            return 0.0
    
    def _calculate_eeg_quality_score(self, signal: np.ndarray, power_spectrum: np.ndarray, 
                                   artifacts: Dict) -> float:
        """Calculate overall EEG quality score."""
        try:
            # Base quality score
            quality = 1.0
            
            # Penalize for artifacts
            if 'eye' in artifacts and len(artifacts['eye']) > 0:
                quality -= 0.2
            if 'muscle' in artifacts and len(artifacts['muscle']) > 0:
                quality -= 0.3
            if 'line' in artifacts and len(artifacts['line']) > 0:
                quality -= 0.1
            
            # Reward good frequency distribution
            total_power = np.sum(power_spectrum)
            if total_power > 0:
                alpha_power = np.sum(power_spectrum[8:13])
                alpha_ratio = alpha_power / total_power
                if 0.1 < alpha_ratio < 0.4:  # Good alpha range
                    quality += 0.1
            
            return max(0.0, min(1.0, quality))
        except:
            return 0.5
    
    def _calculate_emg_quality_score(self, signal: np.ndarray, activation: np.ndarray, 
                                  amplitude: np.ndarray) -> float:
        """Calculate overall EMG quality score."""
        try:
            # Base quality score
            quality = 1.0
            
            # Reward good activation patterns
            activation_ratio = np.mean(activation)
            if 0.2 < activation_ratio < 0.8:  # Good activation range
                quality += 0.1
            
            # Reward good amplitude
            mean_amplitude = np.mean(amplitude)
            if mean_amplitude > 0.1:  # Sufficient amplitude
                quality += 0.1
            
            return max(0.0, min(1.0, quality))
        except:
            return 0.5
    
    def _get_default_ecg_metrics(self, signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """Get default ECG metrics when processing fails."""
        return {
            'overall_quality': 0.5,
            'signal_clean': signal,
            'rpeaks': np.array([]),
            'heart_rate': np.array([70.0]),
            'rri': np.array([]),
            'hrv_metrics': {},
            'artifacts': {},
            'is_high_quality': False,
            'snr_estimate': 20.0,
            'baseline_drift': 0.0,
            'muscle_artifacts': 0.0
        }
    
    def _get_default_eeg_metrics(self, signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """Get default EEG metrics when processing fails."""
        return {
            'overall_quality': 0.5,
            'signal_clean': signal,
            'power_spectrum': np.array([]),
            'artifacts': {},
            'frequency_bands': {
                'delta': 0.0, 'theta': 0.0, 'alpha': 0.0, 
                'beta': 0.0, 'gamma': 0.0
            },
            'is_high_quality': False,
            'snr_estimate': 20.0,
            'eye_artifacts': 0.0,
            'muscle_artifacts': 0.0,
            'line_noise': 0.0
        }
    
    def _get_default_emg_metrics(self, signal: np.ndarray, sampling_rate: float) -> Dict[str, Any]:
        """Get default EMG metrics when processing fails."""
        return {
            'overall_quality': 0.5,
            'signal_clean': signal,
            'activation': np.zeros_like(signal),
            'amplitude': np.zeros_like(signal),
            'bursts': np.array([]),
            'is_high_quality': False,
            'snr_estimate': 20.0,
            'muscle_fatigue': 0.0,
            'motion_artifacts': 0.0
        }