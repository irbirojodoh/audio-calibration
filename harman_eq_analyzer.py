import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.optimize import minimize
from datetime import datetime
import csv
import glob
import os

# Speaker target curve (neutral/flat with room compensation)
# NOTE: This is a CUSTOM approximation, not the Harman Target Curve.
# The Harman Target has ~+4-6 dB bass shelf and different treble characteristics.
# See: Olive (2004) "A Multiple Regression Model for Predicting Loudspeaker Preference"
def speaker_target_curve(frequencies):
    """
    Generate speaker target curve for neutral monitoring.
    
    NOTE: This is a custom approximation for studio monitoring, NOT the Harman
    Target Curve. Key differences from Harman:
    - Bass boost: +2 dB (Harman uses +4-6 dB)
    - Treble: gentle rolloff (Harman uses -1 dB/octave above 2 kHz)
    
    This curve prioritizes:
    - Slight low-end room gain compensation (+2 dB bass)
    - Flat midrange reference
    - Natural high-frequency rolloff (air absorption simulation)
    
    Parameters:
    - frequencies: frequency array in Hz
    
    Returns:
    - target: target magnitude in dB
    """
    target = np.zeros_like(frequencies, dtype=float)
    
    for i, freq in enumerate(frequencies):
        if freq < 20:
            target[i] = 0
        elif freq < 40:
            # Sub-bass: gentle rise for room gain compensation
            target[i] = 2.0 * (freq - 20) / 20
        elif freq < 100:
            # Bass: slight boost (compensates for room absorption)
            target[i] = 2.0
        elif freq < 200:
            # Lower bass: transition to flat
            target[i] = 2.0 - 2.0 * (freq - 100) / 100
        elif freq < 1000:
            # Lower mids to mids: flat (reference)
            target[i] = 0
        elif freq < 2000:
            # Upper mids: flat
            target[i] = 0
        elif freq < 4000:
            # Presence region: very slight lift
            target[i] = 0.5 * (freq - 2000) / 2000
        elif freq < 8000:
            # Upper presence: slight emphasis
            target[i] = 0.5
        elif freq < 12000:
            # Treble: gentle roll-off (natural air absorption)
            target[i] = 0.5 - 1.5 * (freq - 8000) / 4000
        else:
            # High treble: continued gentle roll-off
            target[i] = -1.0 - 1.5 * np.log10(freq / 12000) / np.log10(20000 / 12000)
    
    return target

def read_latest_csv():
    """
    Find and read the most recent frequency response CSV file.
    
    Returns:
    - frequencies, magnitude, phase DataFrames
    """
    csv_files = glob.glob("data/measurements/frequency_response_*.csv")
    
    if not csv_files:
        raise FileNotFoundError("No frequency response CSV files found in current directory.")
    
    # Get the most recent file
    latest_file = max(csv_files, key=os.path.getctime)
    print(f"Reading: {latest_file}")
    
    # Read CSV
    df = pd.read_csv(latest_file)
    
    return df['Frequency (Hz)'].values, df['Magnitude (dB)'].values, df['Phase (degrees)'].values, latest_file

def parametric_eq_response(frequencies, eq_bands):
    """
    Calculate the combined frequency response of parametric EQ bands.
    
    Parameters:
    - frequencies: frequency array
    - eq_bands: list of tuples (center_freq, gain_db, Q)
    
    Returns:
    - response: magnitude response in dB
    """
    response = np.zeros_like(frequencies, dtype=float)
    
    for center_freq, gain_db, Q in eq_bands:
        # Calculate peaking EQ filter response
        for i, freq in enumerate(frequencies):
            if center_freq > 0:
                # Peaking filter formula
                w = 2 * np.pi * freq
                w0 = 2 * np.pi * center_freq
                A = 10 ** (gain_db / 40)  # Convert dB to amplitude
                
                # Simplified peaking filter magnitude response
                bandwidth = w0 / Q
                numerator = (w0 * bandwidth * (A - 1)) ** 2 + (w ** 2 - w0 ** 2) ** 2
                denominator = (w0 * bandwidth) ** 2 + (w ** 2 - w0 ** 2) ** 2
                
                if denominator > 0:
                    mag_ratio = np.sqrt(numerator / denominator)
                    response[i] += 20 * np.log10(mag_ratio + 1e-10)
    
    return response

def optimize_eq_bands(frequencies, measured_response, target_response, num_bands=10):
    """
    Optimize EQ band parameters to match target response.
    
    Parameters:
    - frequencies: frequency array
    - measured_response: measured magnitude in dB
    - target_response: target magnitude in dB
    - num_bands: number of EQ bands to use
    
    Returns:
    - eq_bands: list of optimized (center_freq, gain_db, Q) tuples
    """
    # Apply 1/3 octave smoothing to measured response (standard for audio analysis)
    from scipy.ndimage import uniform_filter1d
    
    # Smooth measured response to reduce noise and room effects
    # Use logarithmic spacing for smoothing (better for audio)
    window_size = 100  # Adjust for more/less smoothing
    measured_smooth = uniform_filter1d(measured_response, size=window_size)
    
    # Define EQ center frequencies (standard 1/3 octave or octave spacing)
    center_freqs = np.array([32, 64, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])[:num_bands]
    
    # Normalize both curves to 1kHz reference (make them relative)
    ref_idx = np.argmin(np.abs(frequencies - 1000))
    measured_normalized = measured_smooth - measured_smooth[ref_idx]
    target_normalized = target_response - target_response[ref_idx]
    
    # Calculate the difference between normalized curves
    correction_needed = target_normalized - measured_normalized
    
    # Simple approach: calculate gain at each center frequency
    eq_bands = []
    
    for center_freq in center_freqs:
        # Find the closest frequency in the array
        idx = np.argmin(np.abs(frequencies - center_freq))
        gain_db = correction_needed[idx]
        
        # Limit gain to reasonable values (±6 dB is more practical for room correction)
        gain_db = np.clip(gain_db, -6, 6)
        
        # Skip bands with very small corrections (< 0.5 dB)
        if abs(gain_db) < 0.5:
            gain_db = 0.0
        
        # Calculate Q factor based on frequency and correction amount
        # Lower frequencies need wider bandwidth (lower Q)
        # Higher frequencies need narrower bandwidth (higher Q)
        # Larger corrections need wider bandwidth to sound more natural
        
        if center_freq < 100:
            # Sub-bass: wide filter for room modes
            base_Q = 0.7
        elif center_freq < 300:
            # Bass: moderate-wide for room interaction
            base_Q = 1.0
        elif center_freq < 1000:
            # Lower mids: standard width
            base_Q = 1.4
        elif center_freq < 4000:
            # Mids to upper mids: slightly narrower
            base_Q = 1.8
        elif center_freq < 8000:
            # Presence: narrow for detail
            base_Q = 2.0
        else:
            # Treble: very narrow to avoid affecting adjacent frequencies
            base_Q = 2.5
        
        # Adjust Q based on gain magnitude - larger gains need wider filters
        gain_factor = 1.0 - (abs(gain_db) / 12.0) * 0.3  # Reduce Q by up to 30% for large gains
        Q = base_Q * gain_factor
        
        # Ensure Q stays within reasonable bounds
        Q = np.clip(Q, 0.5, 3.0)
        
        eq_bands.append((center_freq, gain_db, Q))
    
    return eq_bands

def calculate_corrected_response(frequencies, measured_response, eq_bands):
    """
    Calculate the corrected frequency response after applying EQ.
    
    Parameters:
    - frequencies: frequency array
    - measured_response: original measured response in dB
    - eq_bands: list of (center_freq, gain_db, Q) tuples
    
    Returns:
    - corrected_response: response after EQ in dB
    """
    eq_correction = parametric_eq_response(frequencies, eq_bands)
    return measured_response + eq_correction

def plot_comparison(frequencies, measured, target, corrected, eq_bands, output_file=None):
    """
    Plot the measured, target, and corrected frequency responses.
    """
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("output/corrections", exist_ok=True)
        output_file = f"output/corrections/speaker_eq_analysis_{timestamp}.png"
    
    # Apply smoothing for cleaner visualization
    from scipy.ndimage import uniform_filter1d
    window_size = 50
    
    # Normalize all curves to 1kHz for comparison
    ref_idx = np.argmin(np.abs(frequencies - 1000))
    measured_norm = measured - measured[ref_idx]
    target_norm = target - target[ref_idx]
    corrected_norm = corrected - corrected[ref_idx]
    
    # Smooth the curves
    measured_smooth = uniform_filter1d(measured_norm, size=window_size)
    target_smooth = uniform_filter1d(target_norm, size=window_size)
    corrected_smooth = uniform_filter1d(corrected_norm, size=window_size)
    
    # Standard audio frequencies for x-axis
    standard_freqs = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 
                      250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 
                      2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 
                      12500, 16000, 20000]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Frequency Response Comparison (normalized to 1kHz = 0 dB)
    ax1.semilogx(frequencies, measured_smooth, label='Measured Response', linewidth=2.5, alpha=0.8)
    ax1.semilogx(frequencies, target_smooth, label='Speaker Target', linewidth=2.5, linestyle='--', alpha=0.8)
    ax1.semilogx(frequencies, corrected_smooth, label='Corrected Response (with EQ)', linewidth=2.5, alpha=0.8)
    
    ax1.set_xlabel('Frequency (Hz)', fontsize=12)
    ax1.set_ylabel('Magnitude (dB relative to 1kHz)', fontsize=12)
    ax1.set_title('Frequency Response - Speaker Target Comparison (Normalized to 1kHz)', fontsize=14, fontweight='bold')
    ax1.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax1.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax1.set_xlim([20, 20000])
    ax1.set_ylim([-15, 15])
    ax1.set_xticks(standard_freqs)
    ax1.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    ax1.legend(fontsize=10)
    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    # Plot 2: EQ Correction Curve
    eq_correction = parametric_eq_response(frequencies, eq_bands)
    eq_correction_smooth = uniform_filter1d(eq_correction, size=window_size)
    ax2.semilogx(frequencies, eq_correction_smooth, linewidth=2.5, color='red', label='EQ Correction')
    
    # Mark EQ band center frequencies
    for center_freq, gain_db, Q in eq_bands:
        ax2.plot(center_freq, gain_db, 'o', markersize=10, color='darkred', zorder=5)
        ax2.annotate(f'{int(center_freq)}Hz\n{gain_db:+.1f}dB', 
                    xy=(center_freq, gain_db), 
                    xytext=(10, 10), 
                    textcoords='offset points',
                    fontsize=8,
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
    
    ax2.set_xlabel('Frequency (Hz)', fontsize=12)
    ax2.set_ylabel('Gain (dB)', fontsize=12)
    ax2.set_title('Parametric EQ Correction Curve', fontsize=14, fontweight='bold')
    ax2.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax2.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax2.set_xlim([20, 20000])
    ax2.set_xticks(standard_freqs)
    ax2.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    ax2.legend(fontsize=10)
    ax2.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"\nAnalysis plot saved to: {output_file}")
    return output_file

def save_eq_parameters(eq_bands, output_file=None):
    """
    Save EQ parameters to a CSV file and print them.
    """
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("output/corrections", exist_ok=True)
        output_file = f"output/corrections/speaker_eq_parameters_{timestamp}.csv"
    
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Band', 'Center Frequency (Hz)', 'Gain (dB)', 'Width (octaves)', 'Q Factor', 'Filter Type'])
        
        for i, (center_freq, gain_db, Q) in enumerate(eq_bands, 1):
            # Convert Q to bandwidth (width in octaves)
            width = 2 * np.arcsinh(1 / (2 * Q)) / np.log(2)
            writer.writerow([i, center_freq, f"{gain_db:.2f}", f"{width:.2f}", f"{Q:.2f}", 'Peaking'])
    
    print(f"EQ parameters saved to: {output_file}")
    return output_file

def print_eq_summary(eq_bands):
    """
    Print a formatted summary of EQ parameters.
    """
    print("\n" + "=" * 70)
    print("PARAMETRIC EQ SETTINGS FOR SPEAKER TUNING (nbandeq format)")
    print("=" * 70)
    print(f"{'Band':<6} {'Frequency':<12} {'Gain':<12} {'Width (oct)':<14} {'Type':<12}")
    print("-" * 70)
    
    for i, (center_freq, gain_db, Q) in enumerate(eq_bands, 1):
        # Convert Q to bandwidth (width in octaves) for nbandeq
        # Formula: Width = 2 * asinh(1/(2*Q)) / ln(2)
        width = 2 * np.arcsinh(1 / (2 * Q)) / np.log(2)
        print(f"{i:<6} {center_freq:<12.0f} {gain_db:+.2f} dB      {width:.2f}           Peaking")
    
    print("=" * 70)
    print("\nNOTE: Apply these settings to nbandeq or other bandwidth-based EQ.")
    print("Positive gain = boost, Negative gain = cut")
    print("Width is in octaves (wider = broader frequency range affected)")
    print("=" * 70)

def calculate_error_metrics(frequencies, measured, target, corrected):
    """
    Calculate error metrics before and after EQ correction.
    """
    # Normalize all curves to 1kHz
    ref_idx = np.argmin(np.abs(frequencies - 1000))
    measured_norm = measured - measured[ref_idx]
    target_norm = target - target[ref_idx]
    corrected_norm = corrected - corrected[ref_idx]
    
    # Focus on audible range (20 Hz - 16 kHz)
    mask = (frequencies >= 20) & (frequencies <= 16000)
    
    # RMS error
    rms_before = np.sqrt(np.mean((measured_norm[mask] - target_norm[mask]) ** 2))
    rms_after = np.sqrt(np.mean((corrected_norm[mask] - target_norm[mask]) ** 2))
    
    # Max deviation
    max_dev_before = np.max(np.abs(measured[mask] - target[mask]))
    max_dev_after = np.max(np.abs(corrected[mask] - target[mask]))
    
    print("\n" + "=" * 70)
    print("ERROR METRICS")
    print("=" * 70)
    print(f"RMS Error (20 Hz - 16 kHz):")
    print(f"  Before EQ: {rms_before:.2f} dB")
    print(f"  After EQ:  {rms_after:.2f} dB")
    print(f"  Improvement: {rms_before - rms_after:.2f} dB ({(1 - rms_after/rms_before)*100:.1f}%)")
    print(f"\nMax Deviation:")
    print(f"  Before EQ: {max_dev_before:.2f} dB")
    print(f"  After EQ:  {max_dev_after:.2f} dB")
    print("=" * 70)

def main():
    """
    Main function to analyze frequency response and generate Harman EQ parameters.
    """
    print("=" * 70)
    print("SPEAKER TUNING EQ ANALYZER")
    print("=" * 70)
    
    try:
        # Read the latest CSV file
        frequencies, measured_response, phase, csv_filename = read_latest_csv()
        print(f"Loaded {len(frequencies)} frequency points")
        
        # Generate speaker target curve
        print("\nGenerating speaker target curve...")
        target_response = speaker_target_curve(frequencies)
        
        # Optimize EQ bands
        print("Calculating optimal EQ parameters...")
        num_bands = 10
        eq_bands = optimize_eq_bands(frequencies, measured_response, target_response, num_bands)
        
        # Calculate corrected response
        corrected_response = calculate_corrected_response(frequencies, measured_response, eq_bands)
        
        # Print EQ summary
        print_eq_summary(eq_bands)
        
        # Calculate and print error metrics
        calculate_error_metrics(frequencies, measured_response, target_response, corrected_response)
        
        # Save EQ parameters
        save_eq_parameters(eq_bands)
        
        # Plot comparison
        plot_comparison(frequencies, measured_response, target_response, corrected_response, eq_bands)
        
        print("\n" + "=" * 70)
        print("ANALYSIS COMPLETE!")
        print("=" * 70)
        print("\nGenerated files:")
        print("  - speaker_eq_parameters_*.csv (EQ settings)")
        print("  - speaker_eq_analysis_*.png (visualization)")
        print("\nYou can now apply these EQ settings to your audio system.")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please run frequency_sweep.py first to generate measurement data.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
