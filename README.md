# Audio Frequency Response Calibration

This is a small audio calibration tool I built for my speaker setup (Sony CMT-DX400A).

> **Disclaimer:**
> This is not a scientifically validated tool. I built it mostly to experiment with audio processing and basic calibration, so treat the results as best-effort rather than accurate measurements. If you need something more serious, consider using dedicated calibration tools like Dirac.


## How It Works

The calibration is based on the target curve from [The Relationship between Perception and Measurement of Loudspeaker Sound Quality](https://www.researchgate.net/publication/287536306_The_relationship_between_perception_and_measurement_of_headphone_sound_quality). The paper provides a reference frequency response that is generally perceived as neutral for speakers, and I use that as the baseline.

In practice, the stock target did not sound great in my room, especially in the bass and sub-bass. After some listening tests, I adjusted that part of the curve slightly to avoid the low end sounding too heavy.

The tool generates a logarithmic frequency sweep, plays it through the speakers, records the response, and then compares the measured response against the target curve. From the delta between the two, it generates a set of parametric EQ filters to compensate for peaks and dips in the speaker response.

## Results

This setup is far from ideal. Measurements were done in a non-treated brick wall room using the built-in microphone on an iPhone, so the data is definitely noisy and room-dependent.

Even with those limitations, somehow the difference is noticeable. Before calibration, the sound was unbalanced and dialogue sounded overly bass-heavy. After applying the generated EQ, vocals became clearer and the overall tonal balance felt more natural.



## Features

- **Frequency Sweep Measurement** - Generate and capture audio frequency response using logarithmic chirp signals
- **Noise Floor Subtraction** - Automatic ambient noise removal for cleaner measurements
- **Speaker Target Curve** - Neutral studio monitoring target with room gain compensation
- **Parametric EQ Optimization** - 10-band EQ with adaptive Q factors for frequency response correction
- **Before/After Comparison** - Visual comparison of measurements to verify EQ improvements

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Dependencies

- `numpy` - Array operations and FFT
- `scipy` - Signal processing and chirp generation
- `sounddevice` - Audio I/O (play/record)
- `matplotlib` - Plotting
- `pandas` - CSV handling

## Usage

### 1. Take Initial Measurement

```bash
python frequency_sweep.py
```

This will:
- Record ambient noise (2 seconds)
- Play a 10-second frequency sweep (20 Hz - 20 kHz)
- Calculate magnitude and phase response
- Save results to `data/measurements/` and `output/measurements/`

### 2. Generate EQ Correction Parameters

```bash
python harman_eq_analyzer.py
```

This will:
- Read the latest frequency response measurement
- Compare against the speaker target curve
- Generate optimized 10-band parametric EQ settings
- Save EQ parameters and analysis to `output/corrections/`

### 3. Compare Before/After Measurements

After applying EQ settings:

```bash
# Take a new measurement
python frequency_sweep.py

# Compare measurements
python compare_measurements.py
```

## Project Structure

```
audio_calibration/
├── frequency_sweep.py       # Core measurement tool
├── harman_eq_analyzer.py    # EQ parameter generator
├── compare_measurements.py  # Before/after comparison
├── requirements.txt         # Python dependencies
├── data/
│   └── measurements/        # Frequency response CSVs
└── output/
    ├── measurements/        # Frequency response plots
    └── corrections/         # EQ analysis, parameters, comparisons
```

## Output Files

| File Pattern | Description |
|--------------|-------------|
| `frequency_response_*.csv` | Raw measurement data (1 Hz resolution) |
| `frequency_response_plot_*.png` | Frequency response visualization |
| `speaker_eq_parameters_*.csv` | EQ band settings (frequency, gain, Q, width) |
| `speaker_eq_analysis_*.png` | Target vs measured comparison |
| `measurement_comparison_*.png` | Before/after EQ comparison |

## EQ Parameter Format

The generated CSV contains parameters compatible with parametric EQ plugins:

| Column | Description |
|--------|-------------|
| Center Frequency (Hz) | Band center frequency |
| Gain (dB) | Boost (+) or cut (-), limited to ±6 dB |
| Width (octaves) | Bandwidth in octaves |
| Q Factor | Quality factor |
| Filter Type | Always "Peaking" |

## Technical Details

- **Sweep Type**: Logarithmic chirp (better for audio analysis)
- **Sample Rate**: 48 kHz
- **Duration**: 10 seconds
- **Frequency Range**: 20 Hz - 20 kHz
- **EQ Bands**: 32, 64, 125, 250, 500, 1k, 2k, 4k, 8k, 16k
- **Noise Removal**: Spectral subtraction


## References

- Olive, S., & Welti, T. (2012). The Relationship between Perception and Measurement of Headphone Sound Quality. *133rd Audio Engineering Society Convention*, 2, 881-897.