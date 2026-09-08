# Turntable Speed & Wow/Flutter Analyzer (Streamlit app)

A single Streamlit web app with **two modes**, for measuring turntable
speed accuracy and wow/flutter from two different data sources:

- **Phyphox mode** — analyzes a raw gyroscope CSV export from the
  [Phyphox](https://phyphox.org/) app (phone laid flat on the platter,
  spindle-aligned axis, typically ~100 Hz capture rate). No test record or
  audio signal chain required — the phone's gyroscope measures the
  platter's actual rotational speed directly.
- **Shaknspin mode** — analyzes an RPM-trace CSV export from Shaknspin
  (typically ~500 Hz), independently re-deriving the same standard metrics
  and displaying them alongside Shaknspin's own reported values for direct
  comparison.

Select the mode from the sidebar; each mode has its own file uploader and
settings.

## Architecture

```
app.py             — thin dispatcher: mode selector + memory cleanup
phyphox_mode.py     — Phyphox gyroscope analysis (imported by app.py)
shaknspin_mode.py   — Shaknspin RPM-trace analysis (imported by app.py)
requirements.txt
LICENSE
README.md
```

`app.py` is the only file Streamlit Cloud needs to be pointed at. It does
almost nothing itself beyond presenting the mode selector and calling the
matching module's `render()` function — all the actual analysis and
plotting logic lives in the two mode files, which are otherwise
independent of each other.

## What each mode measures

Both modes report the same standard set of metrics, computed
independently in each:

- Absolute RPM and % speed error vs. nominal (33⅓ / 45 / 78)
- Wow/flutter as:
  - **Unweighted** — raw speed deviation (RMS, 2-sigma/95%)
  - **DIN 45507 / IEC 60386 / AES6-2008 weighted** — using the standard
    perceptual weighting curve (weighted 2-sigma)
  - **JIS-style weighted RMS** — same weighting curve, RMS statistic
  - **AES6/IEC/DIN Wow (0.5–6 Hz) and Flutter (6–100 Hz) bands** — per the
    standard's own frequency-range definitions (confirmed directly from
    the AES6-2008(r2012) standard text), each isolated via bandpass filter
    and reported as RMS
- FFT of the speed-deviation signal — plotted as amplitude spectral
  density (%RMS/√Hz), the standard analog-analyzer convention; the
  numeric peak readings in the summary panel are read from a separate,
  plain amplitude spectrum so they don't shift just because the plot's
  y-axis convention changes
- Histogram of instantaneous speed deviation with a Gaussian overlay
- A synthesized test-tone spectrum (default 3150 Hz) FM-modulated by the
  actual measured speed profile — reproduces the classic analog
  test-record wow/flutter view (a carrier tone with sidebands)
- A polar wow plot — two revolutions of unweighted % speed deviation,
  taken starting right after the edge/steady-state trim, plotted as angle
  (one physical revolution = 360°) vs. radius (deviation from nominal, at
  a fixed %/division). This maps deviation to the platter's physical
  rotation angle, so a bearing high spot, warped platter, or groove-area
  defect that repeats every revolution shows up as a consistent shape
  rather than noise.

Phyphox mode additionally provides:
- An X/Y cross-axis diagnostic panel — checks whether any of the measured
  Z-axis (rotation) speed variation could actually be tip/tilt
  (precession) leaking into the Z reading, rather than genuine turntable
  speed variation

Shaknspin mode additionally provides:
- Shaknspin's own reported values, parsed verbatim from the uploaded
  file's own header, displayed for direct side-by-side comparison
- Shaknspin's own FFT spectrum (parsed from the file's own Freq/Magnitude
  columns), plotted on a log-frequency axis

## 2S statistic

"2S" is AES6-2008's own "2-Sigma" method: an **empirical percentile
threshold** — the peak value P such that only ~4.55% of the actual data
falls beyond ±P, matching what a true Gaussian distribution would predict
for the region beyond ±2σ — not a literal `2 × standard deviation` of the
raw data. Those two calculations agree only when the underlying data is
close to Gaussian; for a signal dominated by a single tone (e.g. a clean
once-per-rev eccentricity), a naive `2×std` calculation overstates the
true AES6 figure substantially. This was validated against a calibration
WAV file with a known 0.3% peak deviation at 4 Hz: the percentile method
gave 0.2994%, matching a reference AES6-compliant tool's reported 0.2990%
almost exactly.

## Filter provenance

The DIN 45507 / IEC 60386 / AES6-2008 weighting filter used in both modes
is **independently derived from scratch**, not copied from any other
project's code.

These three standards specify a shared, publicly documented frequency
weighting curve (peak sensitivity at 4 Hz, attenuating in both directions
— roughly -20 dB by 0.315 Hz and by ~140 Hz). The standard's own published
characteristic points (AES6-2008 Table 1) are facts about the standard,
not anyone's copyrightable code or expression.

The filter was built by:

1. Taking only the standard's published characteristic points as a
   fitting target (no third-party source code was read or referenced).
2. Choosing a triple-real-pole + single-zero + single-extra-pole rational
   transfer function — a standard, generic filter-design technique for
   producing a sharp-but-flexible knee, not something unique to any one
   implementation.
3. Finding the pole/zero locations from scratch via least-squares
   optimization against the published points.

```
H(s) = s^3 * (s + 2*pi*fz) / [ (s + 2*pi*fp1)^3 * (s + 2*pi*fp3) ]

fz  = 292.68716 Hz   (zero)
fp1 = 0.63546 Hz     (triple pole)
fp3 = 11.03491 Hz    (extra pole)
```

Fit quality against the AES6-2008 Table 1 nominal curve: RMS error
0.41 dB, max error 0.74 dB across 0.1–200 Hz — comfortably inside the
standard's own published tolerance bands (±2 to ±4 dB across most of the
range).

**DIN vs. JIS statistic convention:** DIN/IEC/AES6 traditionally report a
weighted peak-like statistic (weighted 2-sigma) while JIS traditionally
reports a weighted RMS statistic. Both are computed here using the same
weighting filter above — the DIN/JIS distinction is a reporting-convention
difference, not a claim that JIS uses a separately verified, different
filter curve.

## License

This project is licensed under the **PolyForm Noncommercial License
1.0.0** — see [`LICENSE`](LICENSE). In short: free to use, modify, and
share for any noncommercial purpose (personal, hobby, research,
educational, nonprofit); commercial use is not permitted under this
license.

## Deployment

1. Push `app.py`, `phyphox_mode.py`, `shaknspin_mode.py`, and
   `requirements.txt` to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and create a new app pointing at this repo with `app.py` as the
   main file.
3. That's it — the sidebar mode selector handles the rest.

## Requirements

See `requirements.txt`: `streamlit`, `numpy`, `pandas`, `matplotlib`,
`scipy`.
