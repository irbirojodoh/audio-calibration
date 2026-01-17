import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
from datetime import datetime
import glob
import os

def speaker_target_curve(frequencies):
    """
    Generate speaker target curve for neutral monitoring.
    Based on studio reference monitor standards with room gain compensation.
    """
    target = np.zeros_like(frequencies, dtype=float)
    
    for i, freq in enumerate(frequencies):
        if freq < 20:
            target[i] = 0
        elif freq < 40:
            target[i] = 2.0 * (freq - 20) / 20
        elif freq < 100:
            target[i] = 2.0
        elif freq < 200:
            target[i] = 2.0 - 2.0 * (freq - 100) / 100
        elif freq < 1000:
            target[i] = 0
        elif freq < 2000:
            target[i] = 0
        elif freq < 4000:
            target[i] = 0.5 * (freq - 2000) / 2000
        elif freq < 8000:
            target[i] = 0.5
        elif freq < 12000:
            target[i] = 0.5 - 1.5 * (freq - 8000) / 4000
        else:
            target[i] = -1.0 - 1.5 * np.log10(freq / 12000) / np.log10(20000 / 12000)
    
    return target

def read_measurement_csv(filename):
    """
    Read a frequency response CSV file.
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"File not found: {filename}")
    
    df = pd.read_csv(filename)
    return df['Frequency (Hz)'].values, df['Magnitude (dB)'].values, df['Phase (degrees)'].values

def list_available_measurements():
    """
    List all available frequency response CSV files.
    """
    csv_files = sorted(glob.glob("data/measurements/frequency_response_*.csv"), key=os.path.getctime)
    
    if not csv_files:
        return []
    
    print("\nAvailable measurements:")
    for i, f in enumerate(csv_files):
        timestamp = os.path.getctime(f)
        dt = datetime.fromtimestamp(timestamp)
        print(f"  [{i+1}] {f} - {dt.strftime('%Y-%m-%d %H:%M:%S')}")
    
    return csv_files

def plot_comparison(freq_before, mag_before, freq_after, mag_after, output_file=None):
    """
    Plot before, after, and target measurements.
    """
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("output/corrections", exist_ok=True)
        output_file = f"output/corrections/measurement_comparison_{timestamp}.png"
    
    # Apply smoothing only
    window_size = 50
    mag_before_smooth = uniform_filter1d(mag_before, size=window_size)
    mag_after_smooth = uniform_filter1d(mag_after, size=window_size)
    
    # Calculate delta (difference between after and before)
    delta = mag_after_smooth - mag_before_smooth
    
    # Standard audio frequencies for x-axis
    standard_freqs = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 
                      250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 
                      2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 
                      12500, 16000, 20000]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Before vs After comparison
    ax1.semilogx(freq_before, mag_before_smooth, label='Before EQ', linewidth=2.5, alpha=0.8, color='red')
    ax1.semilogx(freq_after, mag_after_smooth, label='After EQ', linewidth=2.5, alpha=0.8, color='green')
    ax1.semilogx(freq_before, delta, label='Delta (After - Before)', linewidth=2.0, alpha=0.8, color='blue', linestyle='--')
    
    ax1.set_xlabel('Frequency (Hz)', fontsize=12)
    ax1.set_ylabel('Magnitude (dB)', fontsize=12)
    ax1.set_title('Frequency Response Comparison - Before vs After EQ', fontsize=14, fontweight='bold')
    ax1.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax1.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax1.set_xlim([20, 20000])
    
    # Dynamic y-axis limits based on data
    all_data = np.concatenate([mag_before_smooth, mag_after_smooth, delta])
    y_min = np.floor(np.min(all_data) / 5) * 5 - 2  # Round down to nearest 5 and add margin
    y_max = np.ceil(np.max(all_data) / 5) * 5 + 2   # Round up to nearest 5 and add margin
    ax1.set_ylim([y_min, y_max])
    
    ax1.set_xticks(standard_freqs)
    ax1.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    ax1.legend(fontsize=11, loc='upper right')
    ax1.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    # Plot 2: Delta (difference) only
    ax2.semilogx(freq_before, delta, linewidth=2.5, alpha=0.8, color='blue', label='Delta (After - Before)')
    ax2.fill_between(freq_before, 0, delta, alpha=0.2, color='blue')
    
    ax2.set_xlabel('Frequency (Hz)', fontsize=12)
    ax2.set_ylabel('Change (dB)', fontsize=12)
    ax2.set_title('EQ Effect - Frequency Response Change', fontsize=14, fontweight='bold')
    ax2.grid(True, which='major', alpha=0.5, linewidth=0.8)
    ax2.grid(True, which='minor', alpha=0.2, linewidth=0.5)
    ax2.set_xlim([20, 20000])
    
    # Dynamic y-axis limits for delta plot
    y_min_err = np.floor(np.min(delta) / 5) * 5 - 1  # Round down to nearest 5 and add margin
    y_max_err = np.ceil(np.max(delta) / 5) * 5 + 1   # Round up to nearest 5 and add margin
    # Ensure 0 is visible
    y_min_err = min(y_min_err, -1)
    y_max_err = max(y_max_err, 1)
    ax2.set_ylim([y_min_err, y_max_err])
    
    ax2.set_xticks(standard_freqs)
    ax2.set_xticklabels(['20', '25', '31.5', '40', '50', '63', '80', '100', '125', '160', '200',
                         '250', '315', '400', '500', '630', '800', '1k', '1.25k', '1.6k',
                         '2k', '2.5k', '3.15k', '4k', '5k', '6.3k', '8k', '10k',
                         '12.5k', '16k', '20k'], rotation=45, ha='right', fontsize=8)
    ax2.legend(fontsize=11, loc='upper right')
    ax2.axhline(y=0, color='gray', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"\nComparison plot saved to: {output_file}")
    
    # Calculate and print change metrics
    mask = (freq_before >= 20) & (freq_before <= 16000)
    avg_change = np.mean(delta[mask])
    max_boost = np.max(delta[mask])
    max_cut = np.min(delta[mask])
    rms_change = np.sqrt(np.mean(delta[mask] ** 2))
    
    print("\n" + "=" * 70)
    print("EQ CHANGE METRICS")
    print("=" * 70)
    print(f"Average Change (20 Hz - 16 kHz): {avg_change:+.2f} dB")
    print(f"Maximum Boost: {max_boost:+.2f} dB")
    print(f"Maximum Cut: {max_cut:+.2f} dB")
    print(f"RMS Change: {rms_change:.2f} dB")
    print("=" * 70)

def main():
    """
    Main function to compare before and after measurements.
    """
    print("=" * 70)
    print("MEASUREMENT COMPARISON TOOL")
    print("=" * 70)
    
    try:
        # List available measurements
        csv_files = list_available_measurements()
        
        if len(csv_files) < 1:
            print("\nError: No measurements found. Please run frequency_sweep.py first.")
            return
        
        # Select before measurement
        print("\nSelect BEFORE measurement (baseline):")
        if len(csv_files) == 1:
            before_idx = 0
            print(f"Using: {csv_files[before_idx]}")
        else:
            before_idx = int(input(f"Enter number [1-{len(csv_files)}]: ")) - 1
            if before_idx < 0 or before_idx >= len(csv_files):
                print("Invalid selection.")
                return
        
        before_file = csv_files[before_idx]
        
        # Check if there's a newer measurement
        if len(csv_files) > before_idx + 1:
            print("\nSelect AFTER measurement (with EQ applied):")
            print(f"Suggested: [{len(csv_files)}] {csv_files[-1]} (most recent)")
            after_idx = int(input(f"Enter number [1-{len(csv_files)}]: ")) - 1
            if after_idx < 0 or after_idx >= len(csv_files):
                print("Invalid selection.")
                return
            after_file = csv_files[after_idx]
        else:
            print("\nOnly one measurement found. Please:")
            print("1. Apply the EQ settings from speaker_eq_parameters_*.csv")
            print("2. Run frequency_sweep.py again to take a new measurement")
            print("3. Then run this comparison tool again")
            return
        
        # Read measurements
        print(f"\nReading before measurement: {before_file}")
        freq_before, mag_before, phase_before = read_measurement_csv(before_file)
        
        print(f"Reading after measurement: {after_file}")
        freq_after, mag_after, phase_after = read_measurement_csv(after_file)
        
        # Plot comparison
        print("\nGenerating comparison plot...")
        plot_comparison(freq_before, mag_before, freq_after, mag_after)
        
        print("\n" + "=" * 70)
        print("COMPARISON COMPLETE!")
        print("=" * 70)
        print("\nGenerated file:")
        print("  - measurement_comparison_*.png (visualization)")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\nError: {e}")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
