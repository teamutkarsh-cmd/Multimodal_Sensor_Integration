"""
Basic Usage Example for Multimodal Sensor Fusion Framework

This example demonstrates how to use the framework for basic multimodal sensor fusion.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.fusion.multimodal_fusion import MultimodalFusionFramework
from src.sqa.signal_quality_assessment import SQAProcessor

def generate_sample_signals(duration=10, sampling_rate=250):
    """Generate sample multimodal signals for demonstration."""
    
    # Time vector
    t = np.linspace(0, duration, int(duration * sampling_rate))
    
    # Generate ECG signal (simulated)
    ecg_freq = 1.2  # Heart rate in Hz
    ecg_signal = np.sin(2 * np.pi * ecg_freq * t) + 0.1 * np.random.randn(len(t))
    
    # Generate EEG signal (simulated)
    eeg_freq = 10  # Alpha rhythm in Hz
    eeg_signal = np.sin(2 * np.pi * eeg_freq * t) + 0.05 * np.random.randn(len(t))
    
    # Generate EMG signal (simulated)
    emg_signal = 0.3 * np.random.randn(len(t)) + 0.1 * np.sin(2 * np.pi * 50 * t)
    
    return {
        'ecg': ecg_signal,
        'eeg': eeg_signal,
        'emg': emg_signal
    }, t

def main():
    """Main example function."""
    print("Multimodal Sensor Fusion Framework - Basic Usage Example")
    print("=" * 60)
    
    # Generate sample signals
    print("1. Generating sample multimodal signals...")
    signals, time_vector = generate_sample_signals(duration=5, sampling_rate=250)
    sampling_rates = {'ecg': 250, 'eeg': 250, 'emg': 250}
    
    print(f"   - ECG signal: {len(signals['ecg'])} samples")
    print(f"   - EEG signal: {len(signals['eeg'])} samples") 
    print(f"   - EMG signal: {len(signals['emg'])} samples")
    
    # Initialize Signal Quality Assessment
    print("\n2. Performing Signal Quality Assessment...")
    sqa_processor = SQAProcessor()
    
    quality_metrics = sqa_processor.process_multimodal_signals(signals, sampling_rates)
    
    for sensor, metrics in quality_metrics.items():
        print(f"   - {sensor.upper()}: SNR={metrics.snr_db:.2f} dB, "
              f"Confidence={metrics.confidence_score:.3f}, Quality={metrics.quality_level}")
    
    # Initialize Fusion Framework
    print("\n3. Initializing Multimodal Fusion Framework...")
    framework = MultimodalFusionFramework(
        fusion_strategy="transformer",
        confidence_threshold=0.5,
        device="cpu"
    )
    
    # Perform Fusion
    print("\n4. Performing multimodal sensor fusion...")
    fusion_result = framework.fuse_signals(signals, sampling_rates)
    
    print(f"   - Overall confidence: {fusion_result.overall_confidence:.3f}")
    print(f"   - Fusion weights: {fusion_result.fusion_weights}")
    print(f"   - Fused signal length: {len(fusion_result.fused_signal)} samples")
    
    # Display Results
    print("\n5. Fusion Results Summary:")
    print(f"   - Fused signal mean: {np.mean(fusion_result.fused_signal):.4f}")
    print(f"   - Fused signal std: {np.std(fusion_result.fused_signal):.4f}")
    print(f"   - Processing timestamp: {fusion_result.timestamp}")
    
    # Plot Results (if matplotlib is available)
    try:
        print("\n6. Generating visualization...")
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        
        # Plot individual signals
        for i, (sensor, signal) in enumerate(signals.items()):
            axes[i].plot(time_vector, signal, label=f'{sensor.upper()} Signal')
            axes[i].set_ylabel('Amplitude')
            axes[i].set_title(f'{sensor.upper()} Signal (SNR: {quality_metrics[sensor].snr_db:.1f} dB)')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        # Plot fused signal
        axes[3].plot(time_vector, fusion_result.fused_signal, 
                     label='Fused Signal', color='red', linewidth=2)
        axes[3].set_ylabel('Amplitude')
        axes[3].set_xlabel('Time (s)')
        axes[3].set_title(f'Fused Signal (Confidence: {fusion_result.overall_confidence:.3f})')
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('fusion_results.png', dpi=300, bbox_inches='tight')
        print("   - Visualization saved as 'fusion_results.png'")
        
    except ImportError:
        print("   - Matplotlib not available, skipping visualization")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("The framework successfully fused multimodal sensor data with confidence weighting.")

if __name__ == "__main__":
    main()
