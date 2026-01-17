import numpy as np
import sounddevice as sd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq
import csv
from datetime import datetime

def generate_sweep(duration=5, fs=44100, f0=20, f1=20000):
    """
    Generate a logarithmic frequency sweep (chirp) from f0 to f1.
    
    Parameters:
    - duration: duration in seconds
    - fs: sampling frequency
    - f0: start frequency (Hz)
    - f1: end frequency (Hz)
    """
    t = np.linspace(0, duration, int(fs * duration))
    # Generate logarithmic chirp (better for audio analysis)
    sweep = signal.chirp(t, f0=f0, f1=f1, t1=duration, method='logarithmic')
    
    # Apply fade in/out to avoid clicks
    fade_samples = int(0.1 * fs)  # 100ms fade
    fade_in = np.linspace(0, 1, fade_samples)
    fade_out = np.linspace(1, 0, fade_samples)
    
    sweep[:fade_samples] *= fade_in
    sweep[-fade_samples:] *= fade_out
    
    return sweep, t

def record_noise_floor(duration=2, fs=44100, input_device=None):
    """
    Record ambient noise without playing anything.
    
    Parameters:
    - duration: duration in seconds
    - fs: sampling frequency
    - input_device: input device ID (None for default)
    
    Returns:
    - noise: recorded noise signal
    """
    print(f"\nRecording ambient noise for {duration} seconds...")
    print("Please remain silent.")
    
    noise = sd.rec(
        int(duration * fs),
        samplerate=fs,
        channels=1,
        dtype='float32',
        device=input_device
    )
    sd.wait()
    
    print("Noise floor recording complete!")
    return noise.flatten()

def play_and_record(sweep, fs=44100, input_device=None, output_device=None):
    """
    Play the sweep signal and record simultaneously.
    
    Parameters:
    - sweep: the audio signal to play
    - fs: sampling frequency
    - input_device: input device ID (None for default)
    - output_device: output device ID (None for default)
    
    Returns:
    - recorded: the recorded audio
    """
    print(f"Playing and recording sweep...")
    print(f"Duration: {len(sweep)/fs:.1f} seconds")
    print(f"Frequency range: 20 Hz to 20 kHz")
    
    # For Continuity devices, we need to play and record separately
    # Play the sweep in the background
    print(f"Using input device: {input_device if input_device is not None else 'default'}")
    print(f"Using output device: {output_device if output_device is not None else 'default'}")
    
    try:
        # Use playrec with proper device specification
        recording = sd.playrec(
            sweep.reshape(-1, 1),  # Ensure sweep is column vector for mono output
            samplerate=fs, 
            input_mapping=[1],  # Use first channel of input device
            output_mapping=[1],  # Use first channel of output device
            dtype='float32',
            device=(output_device, input_device)
        )
        sd.wait()  # Wait until playback is finished
        
        return recording.flatten()
        
    except Exception as e:
        print(f"playrec failed: {e}")
        print("Trying alternative method: separate playback and recording...")
        
        # Alternative: record from input only (no simultaneous playback)
        # This is useful when device doesn't support playrec
        import threading
        
        recorded = []
        
        def play():
            sd.play(sweep, samplerate=fs, device=output_device)
        
        def record():
            rec = sd.rec(
                int(len(sweep)),
                samplerate=fs,
                channels=1,
                dtype='float32',
                device=input_device
            )
            recorded.append(rec)
        
        # Start recording first, then playback
        record_thread = threading.Thread(target=record)
        play_thread = threading.Thread(target=play)
        
        record_thread.start()
        play_thread.start()
        
        record_thread.join()
        play_thread.join()
        
        sd.wait()
        
        return recorded[0].flatten()

def analyze_frequency_response(sweep, recorded, fs=44100, noise_floor=None):
    """
    Analyze the frequency response by comparing input and output signals.
    
    Parameters:
    - sweep: original sweep signal
    - recorded: recorded signal
    - fs: sampling frequency
    - noise_floor: ambient noise recording (optional)
    
    Returns:
    - frequencies: frequency array
    - magnitude: magnitude response in dB
    - phase: phase response
    """
    # Compute FFT of both signals
    fft_input = rfft(sweep)
    fft_output = rfft(recorded)
    
    # Subtract noise floor if provided
    if noise_floor is not None:
        print("Applying noise floor subtraction...")
        # Match lengths if necessary
        if len(noise_floor) != len(recorded):
            # Tile or truncate noise to match recording length
            if len(noise_floor) < len(recorded):
                repeats = int(np.ceil(len(recorded) / len(noise_floor)))
                noise_floor = np.tile(noise_floor, repeats)[:len(recorded)]
            else:
                noise_floor = noise_floor[:len(recorded)]
        
        # Compute noise FFT
        fft_noise = rfft(noise_floor)
        
        # Subtract noise spectrum from recorded spectrum (spectral subtraction)
        # Use power spectral subtraction for better results
        power_output = np.abs(fft_output) ** 2
        power_noise = np.abs(fft_noise) ** 2
        
        # Subtract noise power, ensuring non-negative result
        power_clean = np.maximum(power_output - power_noise, 1e-20)
        
        # Reconstruct complex spectrum (keep original phase)
        fft_output = np.sqrt(power_clean) * np.exp(1j * np.angle(fft_output))
    
    # Compute frequency response (transfer function)
    H = fft_output / (fft_input + 1e-10)  # Add small value to avoid division by zero
    
    # Get frequencies
    frequencies = rfftfreq(len(sweep), 1/fs)
    
    # Compute magnitude in dB
    magnitude = 20 * np.log10(np.abs(H) + 1e-10)
    
    # Compute phase
    phase = np.angle(H)
    
    return frequencies, magnitude, phase

def plot_results(frequencies, magnitude, phase, sweep, recorded, fs=44100, filename=None):
    """
    Plot the frequency response and waveforms, and save to file.
    
    Parameters:
    - frequencies: frequency array
    - magnitude: magnitude response in dB
    - phase: phase response
    - sweep: original sweep signal
    - recorded: recorded signal
    - fs: sampling frequency
    - filename: output filename (auto-generated if None)
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("output/measurements", exist_ok=True)
        filename = f"output/measurements/frequency_response_plot_{timestamp}.png"
    
    # Apply smoothing to magnitude and phase for cleaner visualization
    from scipy.ndimage import uniform_filter1d
    window_size = 50  # Smoothing window
    magnitude_smooth = uniform_filter1d(magnitude, size=window_size)
    phase_smooth = uniform_filter1d(phase, size=window_size)
    
    # Standard audio frequencies for x-axis ticks (ISO preferred frequencies)
    standard_freqs = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 
                      250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 
                      2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 
                      12500, 16000, 20000]
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    # Plot 1: Magnitude Response
    ax1 = axes[0]
    ax1.semilogx(frequencies, magnitude_smooth, linewidth=2)
    ax1.set_xlabel('Frequency (Hz)')
    ax1.set_ylabel('Magnitude (dB)')
    ax1.set_title('Frequency Response - Magnitude')
    ax1.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax1.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax1.set_xlim([20, 20000])
    ax1.set_xticks(standard_freqs)
    ax1.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5, label='0 dB')
    ax1.legend()
    
    # Plot 2: Phase Response
    ax2 = axes[1]
    ax2.semilogx(frequencies, np.degrees(phase_smooth), linewidth=2)
    ax2.set_xlabel('Frequency (Hz)')
    ax2.set_ylabel('Phase (degrees)')
    ax2.set_title('Frequency Response - Phase')
    ax2.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax2.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax2.set_xlim([20, 20000])
    ax2.set_xticks(standard_freqs)
    ax2.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    
    # Plot 3: Waveforms (first 0.5 seconds)
    ax3 = axes[2]
    duration_plot = 0.5  # seconds
    samples_plot = int(duration_plot * fs)
    time = np.arange(samples_plot) / fs
    
    ax3.plot(time, sweep[:samples_plot], label='Original Sweep', alpha=0.7)
    ax3.plot(time, recorded[:samples_plot], label='Recorded', alpha=0.7)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Amplitude')
    ax3.set_title('Waveform Comparison (first 0.5s)')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved to: {filename}")
    return filename

def save_to_csv(frequencies, magnitude, phase, filename=None):
    """
    Save frequency response data to CSV file with 1 Hz spacing.
    
    Parameters:
    - frequencies: frequency array
    - magnitude: magnitude response in dB
    - phase: phase response in radians
    - filename: output filename (auto-generated if None)
    """
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("data/measurements", exist_ok=True)
        filename = f"data/measurements/frequency_response_{timestamp}.csv"
    
    # Create 1 Hz spaced frequency array from 20 Hz to 20000 Hz
    freq_1hz = np.arange(20, 20001, 1)
    
    # Interpolate magnitude and phase to 1 Hz spacing
    mag_1hz = np.interp(freq_1hz, frequencies, magnitude)
    phase_1hz = np.interp(freq_1hz, frequencies, phase)
    
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Frequency (Hz)', 'Magnitude (dB)', 'Phase (degrees)'])
        
        for freq, mag, ph in zip(freq_1hz, mag_1hz, phase_1hz):
            writer.writerow([freq, mag, np.degrees(ph)])
    
    print(f"\nResults saved to: {filename}")
    return filename

def main():
    """
    Main function to run the frequency sweep test.
    """
    # Parameters
    duration = 10  # seconds
    fs = 48000  # sampling frequency
    f0 = 20  # start frequency
    f1 = 20000  # end frequency
    
    print("=" * 50)
    print("Frequency Sweep Audio Test")
    print("=" * 50)
    
    # Generate sweep
    print("\nGenerating frequency sweep...")
    sweep, t = generate_sweep(duration=duration, fs=fs, f0=f0, f1=f1)
    
    # Normalize amplitude to prevent clipping
    sweep = sweep * 0.5
    
    # List available audio devices
    print("\nAvailable audio devices:")
    print(sd.query_devices())
    
    # Play and record
    try:
        # First, record ambient noise
        noise_floor = record_noise_floor(duration=2, fs=fs, input_device=0)
        
        # Then play and record sweep
        recorded = play_and_record(sweep, fs=fs, input_device=0)
        print("Recording complete!")
        
        # Analyze frequency response with noise floor subtraction
        print("\nAnalyzing frequency response...")
        frequencies, magnitude, phase = analyze_frequency_response(sweep, recorded, fs=fs, noise_floor=noise_floor)
        
        # Save results to CSV
        save_to_csv(frequencies, magnitude, phase)
        
        # Plot results
        print("Plotting results...")
        plot_results(frequencies, magnitude, phase, sweep, recorded, fs=fs)
        
        print("\nTest complete!")
        
    except Exception as e:
        print(f"\nError during playback/recording: {e}")
        print("Make sure your audio devices are properly configured.")

if __name__ == "__main__":
    main()
