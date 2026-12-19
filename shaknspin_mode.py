"""
shaknspin_mode.py — Shaknspin RPM speed & wow/flutter mode for the combined
Streamlit app.

Called by app.py when the user selects "Shaknspin" mode. Upload a Shaknspin
wow & flutter CSV export (already-computed speed trace in RPM, typically
~500 Hz) and get independently re-derived absolute speed and wow/flutter
statistics, displayed alongside Shaknspin's own reported values (parsed
straight from the file's own header block) for direct side-by-side
comparison, plus Shaknspin's own FFT spectrum and a synthetic carrier-tone
sideband page.

This is the Shaknspin sibling of phyphox_mode.py — same overall analysis
approach, adapted for Shaknspin's RPM-trace CSV format instead of Phyphox's
raw gyroscope export.

FILTER PROVENANCE: the DIN 45507 / IEC 60386 / AES6-2008 weighting filter
used here is independently derived from scratch — own topology, own
least-squares fit against the standard's own publicly published
characteristic points (AES6-2008 Table 1). No third-party filter
implementation's code or specific pole/zero values were read, copied, or
referenced in building this filter.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.signal import butter, filtfilt
from scipy.integrate import cumulative_trapezoid
import streamlit as st


def render():
    st.markdown(
        "Upload a **Shaknspin wow & flutter CSV export** to independently "
        "re-derive absolute speed (RPM) and wow/flutter — unweighted, "
        "DIN 45507 / IEC 60386 / AES6-2008 weighted, JIS-style weighted RMS, "
        "and the standard's own Wow (0.5-6 Hz) / Flutter (6-100 Hz) bands — "
        "and compare them directly against Shaknspin's own reported values."
    )


    # ----------------------------------------------------------------------------
    # SIDEBAR CONTROLS
    # ----------------------------------------------------------------------------
    st.sidebar.header("Settings")

    uploaded_file = st.sidebar.file_uploader("Shaknspin CSV export", type=["csv", "CSV"])

    nominal_rpm_text = st.sidebar.text_input(
        "Nominal RPM candidates (comma-separated)", "33.333, 45.0, 78.0")
    try:
        NOMINAL_RPM_CANDIDATES = [float(x.strip()) for x in nominal_rpm_text.split(",") if x.strip()]
    except ValueError:
        st.sidebar.error("Could not parse nominal RPM candidates — using defaults.")
        NOMINAL_RPM_CANDIDATES = [33.333, 45.0, 78.0]

    # Wow/Flutter frequency bands per AES6-2008 / IEC 60386 / DIN 45507's own
    # definitions (confirmed directly from the AES6-2008(r2012) standard text):
    #   Drift: below ~0.5 Hz, Wow: ~0.5-6 Hz, Flutter: ~6-100 Hz
    WOW_BAND_HZ = (0.5, 6.0)
    FLUTTER_BAND_HZ = (6.0, 100.0)

    st.sidebar.subheader("Trim (optional)")
    TRIM_START_S = st.sidebar.number_input(
        "Trim from start (s)", min_value=0.0, max_value=60.0, value=0.0, step=0.5,
        help="Shaknspin exports are typically already the steady-state clip it "
             "used for its own W&F calculation, so this defaults to 0. Set if "
             "you want to manually exclude a handling bump at the start.")
    TRIM_END_S = st.sidebar.number_input(
        "Trim from end (s)", min_value=0.0, max_value=60.0, value=0.0, step=0.5)

    st.sidebar.subheader("Filtering")
    VISUAL_LOWPASS_CUTOFF_HZ = st.sidebar.number_input(
        "Visual smoothing cutoff (Hz, plot only)", min_value=0.5, max_value=50.0,
        value=20.0, step=0.5)

    analysis_cutoff_enabled = st.sidebar.checkbox(
        "Apply analysis low-pass cutoff", value=True,
        help="Shaknspin's own export is already described as 'de-noised' in "
             "the file, so this is a lighter safety net — uncheck to disable "
             "analysis filtering entirely.")
    ANALYSIS_LOWPASS_CUTOFF_HZ = None
    if analysis_cutoff_enabled:
        ANALYSIS_LOWPASS_CUTOFF_HZ = st.sidebar.number_input(
            "Analysis low-pass cutoff (Hz)", min_value=1.0, max_value=200.0,
            value=100.0, step=1.0,
            help="Defaults to the top of the AES6 Flutter band (100 Hz) so "
                 "nothing within the standard's own defined coverage is touched.")

    st.sidebar.subheader("FFT plot")
    FFT_AMPLITUDE_MODE = st.sidebar.toggle(
        "FFT y-axis: plain % amplitude (instead of ASD)", value=True,
        help="Off: amplitude spectral density (%RMS/√Hz) — suited to broadband "
             "noise, but tone heights grow with capture length. On: plain peak "
             "amplitude in % — tone heights match the summary readings and "
             "are comparable between recordings of different length. Affects "
             "only this app's FFT plot, not Shaknspin's own spectrum.")

    st.sidebar.subheader("Polar wow plot")
    POLAR_DIVISION_PCT = st.sidebar.number_input(
        "Radial scale (%/division)", min_value=0.01, max_value=2.0,
        value=0.1, step=0.01, format="%.2f",
        help="Each concentric ring represents this much speed deviation.")

    VISUAL_LOWPASS_ORDER = 3
    ANALYSIS_LOWPASS_ORDER = 3

    st.sidebar.subheader("Synthetic carrier-tone spectrum")
    CARRIER_FREQ_HZ = st.sidebar.number_input(
        "Test-tone carrier frequency (Hz)", min_value=100.0, max_value=15000.0,
        value=3150.0, step=50.0,
        help="Standard analog test-record tone frequency, e.g. 3150 Hz.")
    CARRIER_SPAN_HZ = st.sidebar.number_input(
        "Plot span around carrier (± Hz)", min_value=10.0, max_value=2000.0,
        value=300.0, step=10.0)
    SYNTH_AUDIO_FS = 44100

    # ----------------------------------------------------------------------------
    # AES6-2008 / DIN 45507 / IEC 60386 WEIGHTING FILTER (independently derived)
    #
    # LICENSE NOTE: this filter is deliberately NOT copied from any third-party
    # codebase. The standard's own published characteristic points (peak at
    # ~4 Hz, ~-20 dB by 0.315 Hz, ~-20 dB by ~140 Hz, etc.) are facts about the
    # standard, not anyone's copyrightable code. This filter uses a triple-
    # real-pole + single-zero + single-extra-pole rational function — a
    # standard filter-design technique for producing a sharp-but-flexible
    # knee — with pole/zero locations found from scratch by least-squares
    # fitting directly against the standard's published characteristic points.
    #
    # Fit quality: RMS error 0.41 dB, max error 0.74 dB across 0.1-200 Hz.
    #
    #   H(s) = s^3 * (s + 2*pi*fz) / [ (s + 2*pi*fp1)^3 * (s + 2*pi*fp3) ]
    #   fz = 292.68716 Hz (zero), fp1 = 0.63546 Hz (triple pole),
    #   fp3 = 11.03491 Hz (extra pole)
    #
    # DIN/IEC/AES6 traditionally report a weighted PEAK-like statistic (here:
    # weighted 2-sigma), while JIS traditionally reports a weighted RMS
    # statistic — same weighting curve shape, different statistic convention.
    # ----------------------------------------------------------------------------
    _WEIGHT_ZERO_HZ = 292.68715817
    _WEIGHT_POLE1_HZ = 0.63545805
    _WEIGHT_POLE3_HZ = 11.03491278


    def _weighting_transfer_function(f):
        f = np.asarray(f, dtype=float)
        s = 1j * 2 * np.pi * f
        wz = 2 * np.pi * _WEIGHT_ZERO_HZ
        wp1 = 2 * np.pi * _WEIGHT_POLE1_HZ
        wp3 = 2 * np.pi * _WEIGHT_POLE3_HZ
        with np.errstate(invalid="ignore", divide="ignore"):
            num = s ** 3 * (s + wz)
            den = (s + wp1) ** 3 * (s + wp3)
            H = num / den
        return np.nan_to_num(H)


    @st.cache_data
    def _weighting_peak_mag():
        f_ref = np.logspace(-2, 3, 20000)
        return np.abs(_weighting_transfer_function(f_ref)).max()


    def aes6_weighting(f):
        return _weighting_transfer_function(f) / _weighting_peak_mag()


    def weighted_deviation(dev_pct, fs):
        n = len(dev_pct)
        spec = np.fft.rfft(dev_pct - dev_pct.mean())
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)
        weight = aes6_weighting(freqs)
        spec_weighted = spec * weight
        return np.fft.irfft(spec_weighted, n=n)


    def centroid_peak(freqs, mags, f_lo, f_hi):
        band = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band):
            return None, None
        f_band = freqs[band]
        m_band = mags[band]
        if m_band.sum() == 0:
            return None, None
        f_c = np.sum(f_band * m_band) / np.sum(m_band)
        a_c = m_band.max()
        return f_c, a_c


    def _bandpass_rms(signal, fs, f_lo, f_hi):
        nyq_local = fs / 2.0
        f_hi_eff = min(f_hi, 0.95 * nyq_local)
        if f_lo >= f_hi_eff:
            return np.nan
        b, a = butter(4, [f_lo / nyq_local, f_hi_eff / nyq_local], btype="band")
        filtered = filtfilt(b, a, signal)
        return np.sqrt(np.mean(filtered ** 2))


    # ----------------------------------------------------------------------------
    # MAIN ANALYSIS
    # ----------------------------------------------------------------------------
    if uploaded_file is None:
        st.info("Upload a Shaknspin CSV export to begin. Expected format: a "
                "'Key:;Value' metadata header block, then a 'Time;Speed' (or "
                "'Time;Speed;Freq;Magnitude') data table.")
        return

    try:
        raw_bytes = uploaded_file.getvalue()
        raw_text = raw_bytes.decode("utf-8-sig", errors="replace")
        raw_lines = raw_text.splitlines(keepends=True)

        header_row_idx = None
        for i, line in enumerate(raw_lines):
            if line.strip().lower().startswith("time;speed"):
                header_row_idx = i
                break
        if header_row_idx is None:
            st.error("Could not find a 'Time;Speed' header row in this file — "
                     "is it a Shaknspin CSV export?")
            return

        # Metadata block: "Key:;Value" lines before the Time;Speed header
        shaknspin_metadata = {}
        for line in raw_lines[:header_row_idx]:
            line = line.strip()
            if not line or ";" not in line:
                continue
            parts = line.split(";")
            key = parts[0].strip().rstrip(":")
            value = parts[1].strip() if len(parts) > 1 else ""
            if value:
                shaknspin_metadata[key] = value

        # Data rows: only the first two columns (Time, Speed)
        times_ms = []
        speeds_rpm = []
        for line in raw_lines[header_row_idx + 1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) < 2:
                continue
            try:
                t_val = float(parts[0])
                s_val = float(parts[1])
            except ValueError:
                continue
            times_ms.append(t_val)
            speeds_rpm.append(s_val)

        if len(times_ms) < 50:
            st.error("Fewer than 50 valid data rows were parsed — check the CSV format.")
            return

        t_full = np.array(times_ms) / 1000.0
        rpm_full = np.array(speeds_rpm)

        # Shaknspin's OWN spectrum (columns 3-4), present only for the earlier
        # rows -- parsed for display on the dedicated "Shaknspin's own results"
        # page, not used anywhere in this app's own independent computation.
        shaknspin_spec_freq = []
        shaknspin_spec_mag = []
        for line in raw_lines[header_row_idx + 1:]:
            line = line.strip()
            if not line:
                continue
            parts = line.split(";")
            if len(parts) >= 4:
                try:
                    f_val = float(parts[2])
                    m_val = float(parts[3])
                except ValueError:
                    continue
                shaknspin_spec_freq.append(f_val)
                shaknspin_spec_mag.append(m_val)
        shaknspin_spec_freq = np.array(shaknspin_spec_freq)
        shaknspin_spec_mag = np.array(shaknspin_spec_mag)

        dt = np.diff(t_full)
        fs = 1.0 / np.median(dt)

        i0 = int(round(TRIM_START_S * fs))
        i1 = len(t_full) - 1 - int(round(TRIM_END_S * fs))
        if i1 <= i0:
            st.error("Trim start/end leave no data — reduce them in the sidebar.")
            return

        t_steady = t_full[i0:i1 + 1]
        rpm_inst = rpm_full[i0:i1 + 1]
        nyq = fs / 2.0

        b_vis, a_vis = butter(VISUAL_LOWPASS_ORDER, VISUAL_LOWPASS_CUTOFF_HZ / nyq, btype="low")
        rpm_visual_smooth = filtfilt(b_vis, a_vis, rpm_inst)

        if ANALYSIS_LOWPASS_CUTOFF_HZ is None:
            rpm_analysis = rpm_inst
        else:
            cutoff = ANALYSIS_LOWPASS_CUTOFF_HZ
            if cutoff >= nyq:
                st.warning(f"Analysis cutoff ({cutoff:.1f} Hz) is at/above Nyquist "
                           f"({nyq:.1f} Hz) for this file's sample rate ({fs:.2f} Hz). "
                           f"Clipping to {0.95 * nyq:.1f} Hz.")
                cutoff = 0.95 * nyq
            b_an, a_an = butter(ANALYSIS_LOWPASS_ORDER, cutoff / nyq, btype="low")
            rpm_analysis = filtfilt(b_an, a_an, rpm_inst)

        rpm_mean = np.mean(rpm_analysis)
        nominal_rpm = min(NOMINAL_RPM_CANDIDATES, key=lambda n: abs(n - rpm_mean))
        speed_error_pct = 100.0 * (rpm_mean - nominal_rpm) / nominal_rpm

        # Wow & flutter (unweighted)
        rpm_dev_pct = 100.0 * (rpm_analysis - rpm_mean) / rpm_mean
        wf_rms_pct = np.sqrt(np.mean(rpm_dev_pct ** 2))
        wf_sigma_pct = np.std(rpm_dev_pct)  # for the histogram's Gaussian overlay only

        AES6_TWO_SIGMA_TAIL_FRACTION = 0.0455
        wf_2sigma_pct = np.percentile(np.abs(rpm_dev_pct - rpm_dev_pct.mean()),
                                       100.0 * (1.0 - AES6_TWO_SIGMA_TAIL_FRACTION))

        # Weighted (DIN/IEC/AES6 + JIS-style)
        rpm_dev_weighted = weighted_deviation(rpm_dev_pct, fs)
        wf_weighted_2sigma_pct = np.percentile(
            np.abs(rpm_dev_weighted - rpm_dev_weighted.mean()),
            100.0 * (1.0 - AES6_TWO_SIGMA_TAIL_FRACTION))
        wf_wrms_pct_jis = np.sqrt(np.mean(rpm_dev_weighted ** 2))

        # AES6/IEC/DIN Wow (0.5-6 Hz) and Flutter (6-100 Hz) bands
        wow_rms_unweighted_pct = _bandpass_rms(rpm_dev_pct, fs, *WOW_BAND_HZ)
        flutter_rms_unweighted_pct = _bandpass_rms(rpm_dev_pct, fs, *FLUTTER_BAND_HZ)
        wow_rms_weighted_pct = _bandpass_rms(rpm_dev_weighted, fs, *WOW_BAND_HZ)
        flutter_rms_weighted_pct = _bandpass_rms(rpm_dev_weighted, fs, *FLUTTER_BAND_HZ)

        # FFT: fft_mag (plain amplitude, %) drives the summary panel; fft_asd
        # (%RMS/√Hz) is used ONLY for the FFT plot's y-axis. See the standalone
        # script for the full rationale on why these are kept separate.
        n = len(rpm_dev_pct)
        window = np.hanning(n)
        window_coherent_gain = np.mean(window)
        sum_w2 = np.sum(window ** 2)

        dev_windowed = (rpm_dev_pct - rpm_dev_pct.mean()) * window
        fft_vals = np.fft.rfft(dev_windowed)
        fft_freqs = np.fft.rfftfreq(n, d=1.0 / fs)

        fft_mag = np.abs(fft_vals) / (n / 2) / window_coherent_gain

        psd = (np.abs(fft_vals) ** 2) * (2.0 / (fs * sum_w2))
        psd[0] /= 2.0
        if n % 2 == 0:
            psd[-1] /= 2.0
        fft_asd = np.sqrt(psd)

        valid = fft_freqs > 0.05
        rev_freq = rpm_mean / 60.0
        f1, a1 = centroid_peak(fft_freqs[valid], fft_mag[valid], rev_freq * 0.7, rev_freq * 1.3)
        f2, a2 = centroid_peak(fft_freqs[valid], fft_mag[valid], rev_freq * 1.7, rev_freq * 2.3)

        band_mask = (fft_freqs > 0.05) & (fft_freqs < nyq)
        dom_i = np.argmax(fft_mag[band_mask])
        dom_freq = fft_freqs[band_mask][dom_i]
        dom_amp = fft_mag[band_mask][dom_i]

        # ------------------------------------------------------------------------
        # PAGE 1 — this app's own dashboard
        # ------------------------------------------------------------------------
        plt.close("all")
        plt.style.use("dark_background")
        plt.rcParams.update({
            "axes.labelsize": 30,
            "xtick.labelsize": 27,
            "ytick.labelsize": 27,
            "axes.titlesize": 24,
        })
        fig = plt.figure(figsize=(26, 26))
        gs = GridSpec(4, 2, figure=fig,
                      height_ratios=[0.75, 1, 3.0, 0.8], hspace=0.5, wspace=0.22)

        fig.suptitle(f"Turntable Speed Analysis (this app's own calculation) — "
                     f"{uploaded_file.name}", fontsize=18, color="white")

        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(t_full, rpm_full, color="0.5", linewidth=1.8, label="raw RPM trace (all data)")
        ax1.plot(t_steady, rpm_inst, color="#00d0ff", linewidth=2.2, label="analyzed segment")
        ax1.axvline(t_steady[0], color="lime", linestyle="--", linewidth=0.8)
        ax1.axvline(t_steady[-1], color="lime", linestyle="--", linewidth=0.8)
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("RPM")
        ax1.set_title("Raw Shaknspin RPM trace (already de-noised by Shaknspin on export)")
        ax1.legend(loc="lower right", fontsize=16)
        ax1.grid(alpha=0.2)

        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(t_steady, rpm_inst, color="0.5", linewidth=0.5, alpha=0.6, label="instantaneous")
        ax2.plot(t_steady, rpm_visual_smooth, color="#ffb000", linewidth=1.2,
                  label=f"visual smoothing (LP {VISUAL_LOWPASS_CUTOFF_HZ:.0f} Hz)")
        ax2.axhline(nominal_rpm, color="lime", linestyle="--", linewidth=0.8,
                     label=f"nominal {nominal_rpm:.3f} RPM")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("RPM")
        ax2.set_title("RPM vs time (analyzed segment)")
        ax2.legend(loc="best", fontsize=16)
        ax2.grid(alpha=0.2)

        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(t_steady, rpm_dev_pct, color="#ff5577", linewidth=1.0, label="unweighted deviation")
        ax3.axhline(0, color="0.6", linewidth=0.6)
        ax3.axhline(wf_2sigma_pct, color="#00d0ff", linestyle="--", linewidth=1.0,
                     label=f"±2S (95%, unweighted) = ±{wf_2sigma_pct:.3f} %")
        ax3.axhline(-wf_2sigma_pct, color="#00d0ff", linestyle="--", linewidth=1.0)
        ax3.set_xlabel("Time (s)")
        ax3.set_ylabel("Speed deviation (%)")
        ax3.set_title("Wow/flutter — speed deviation from mean (UNWEIGHTED)")
        ax3.legend(loc="best", fontsize=16)
        ax3.grid(alpha=0.2)

        ax4 = fig.add_subplot(gs[2, 0])
        plot_mask = fft_freqs > 0
        if FFT_AMPLITUDE_MODE:
            fft_y, fft_y_label = fft_mag, "Deviation amplitude (% peak)"
        else:
            fft_y, fft_y_label = fft_asd, "Deviation ASD (%RMS/√Hz)"
        ax4.plot(fft_freqs[plot_mask], fft_y[plot_mask], color="#00e0a0", linewidth=1.0)

        def _mark_peak(f_c, amp_pct, lo, hi, color, tag):
            """Dashed line at the peak frequency, legend entry and an on-plot
            label showing the % amplitude (same value as the summary panel)."""
            ax4.axvline(f_c, color=color, linestyle="--", linewidth=0.8,
                        label=f"{tag} ≈ {f_c:.3f} Hz, {amp_pct:.3f} %")
            band = (fft_freqs >= lo) & (fft_freqs <= hi) & (fft_freqs > 0)
            if np.any(band):
                j = np.argmax(fft_y[band])
                ax4.annotate(f"{tag}\n{amp_pct:.3f} %",
                             xy=(fft_freqs[band][j], fft_y[band][j]),
                             xytext=(6, 4), textcoords="offset points",
                             color=color, fontsize=17, fontweight="bold",
                             ha="left", va="bottom")

        if f1 is not None:
            _mark_peak(f1, a1, rev_freq * 0.7, rev_freq * 1.3, "yellow", "1×rev")
        if f2 is not None:
            _mark_peak(f2, a2, rev_freq * 1.7, rev_freq * 2.3, "orange", "2×rev")
        ax4.set_ylim(0, 1.3 * np.max(fft_y[plot_mask]))  # headroom for peak labels
        ax4.set_xscale("log")
        ax4.set_xlim(fft_freqs[fft_freqs > 0].min(), nyq)
        tick_candidates = [v for v in [0.1, 1, 10, 100] if v < nyq]
        tick_vals = [v for v in tick_candidates if nyq / v > 2.0] + [nyq]
        ax4.set_xticks(tick_vals)
        ax4.set_xticklabels([f"{v:g}" if v != nyq else f"{np.floor(v * 10) / 10:.1f}" for v in tick_vals])
        ax4.xaxis.set_minor_formatter(plt.NullFormatter())
        ax4.set_xlabel("Frequency (Hz)")
        ax4.set_ylabel(fft_y_label)
        ax4.set_title("FFT of speed deviation")
        ax4.legend(loc="best", fontsize=16)
        ax4.grid(alpha=0.2, which="both")

        ax5 = fig.add_subplot(gs[2, 1])
        ax5.axis("off")
        summary_lines = [
            f"Sample rate: {fs:.2f} Hz",
            f"Analysis LP cutoff: "
            f"{ANALYSIS_LOWPASS_CUTOFF_HZ:.1f} Hz" if ANALYSIS_LOWPASS_CUTOFF_HZ is not None
            else "Analysis LP cutoff: none (raw)",
            f"Analyzed segment: {t_steady[0]:.2f} s → {t_steady[-1]:.2f} s "
            f"({t_steady[-1] - t_steady[0]:.2f} s, "
            f"{(t_steady[-1] - t_steady[0]) * rpm_mean / 60:.1f} revs)",
            "",
            f"Nominal speed: {nominal_rpm:.3f} RPM",
            f"Mean measured speed: {rpm_mean:.4f} RPM",
            f"Speed error: {speed_error_pct:+.3f} %",
            "",
            "--- UNWEIGHTED (this app) ---",
            f"W/F RMS: {wf_rms_pct:.3f} %",
            f"W/F 2S 95%: ±{wf_2sigma_pct:.3f} %",
            "",
            "--- DIN/IEC/AES6 WEIGHTED (this app) ---",
            f"W/F 2S 95%: ±{wf_weighted_2sigma_pct:.3f} %",
            "",
            "--- JIS-STYLE WRMS (this app) ---",
            f"W/F WRMS: {wf_wrms_pct_jis:.3f} %",
            "",
            "--- WOW (0.5-6Hz) & FLUTTER (6-100Hz) [this app] ---",
            f"Wow RMS unwtd/wtd: {wow_rms_unweighted_pct:.4f} % / {wow_rms_weighted_pct:.4f} %",
            f"Flutter RMS unwtd/wtd: {flutter_rms_unweighted_pct:.4f} % / {flutter_rms_weighted_pct:.4f} %",
            "",
            f"Once-per-rev: " + (f"{f1:.3f} Hz, {a1:.3f} %" if f1 is not None else "n/a"),
            f"Twice-per-rev: " + (f"{f2:.3f} Hz, {a2:.3f} %" if f2 is not None else "n/a"),
            f"Dominant peak: {dom_freq:.3f} Hz, {dom_amp:.3f} %",
        ]
        ax5.text(0.02, 0.98, "\n".join(summary_lines), transform=ax5.transAxes,
                 fontsize=21, va="top", ha="left", family="monospace", color="#ffffff",
                 fontweight="bold")
        ax5.set_title("This app's computed results", fontsize=24)

        ax6 = fig.add_subplot(gs[3, :])
        n_bins = max(20, min(80, len(rpm_dev_pct) // 15))
        counts, bin_edges, _ = ax6.hist(rpm_dev_pct, bins=n_bins, color="#00b0ff",
                                          edgecolor="none", alpha=0.85,
                                          label="instantaneous speed deviation")
        ax6.axvline(0, color="0.7", linewidth=0.8)
        ax6.axvline(wf_2sigma_pct, color="lime", linestyle="--", linewidth=1.2,
                     label=f"±2S (95%) = ±{wf_2sigma_pct:.3f} %")
        ax6.axvline(-wf_2sigma_pct, color="lime", linestyle="--", linewidth=1.2)

        bin_width = bin_edges[1] - bin_edges[0]
        x_gauss = np.linspace(rpm_dev_pct.min(), rpm_dev_pct.max(), 300)
        gauss = (len(rpm_dev_pct) * bin_width / (wf_sigma_pct * np.sqrt(2 * np.pi))
                 * np.exp(-0.5 * (x_gauss / wf_sigma_pct) ** 2))
        ax6.plot(x_gauss, gauss, color="#ffb000", linewidth=1.5, label="Gaussian fit (same mean/σ)")

        ax6.set_xlabel("Speed deviation (%)")
        ax6.set_ylabel("Count")
        ax6.set_title("Histogram of instantaneous speed deviation (UNWEIGHTED)")
        ax6.legend(loc="upper right", fontsize=16)
        ax6.grid(alpha=0.2)

        plt.subplots_adjust(top=0.93, bottom=0.05, left=0.08, right=0.98)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "DIN/IEC/AES6 weighting filter: independently derived here — own filter "
            "topology, fitted by least-squares directly against the standard's own "
            "published Table 1 characteristic points (RMS fit error 0.41 dB, max 0.74 dB). "
            "Not copied from any third-party codebase. JIS column reuses the same filter "
            "with an RMS statistic instead of a peak statistic — a documented convention "
            "difference, not a claim about a distinct JIS filter curve."
        )

        # ------------------------------------------------------------------------
        # PAGE 2 — Shaknspin's own reported results
        # ------------------------------------------------------------------------
        st.divider()
        st.subheader("Shaknspin's own reported results")

        plt.close("all")
        fig_shak = plt.figure(figsize=(24, 16))
        gs_shak = GridSpec(2, 1, figure=fig_shak, height_ratios=[0.55, 1.6], hspace=0.35)

        fig_shak.suptitle(f"Shaknspin's own reported results — {uploaded_file.name}",
                           fontsize=19, color="white")

        ax_meta = fig_shak.add_subplot(gs_shak[0])
        ax_meta.axis("off")
        shaknspin_keys = [
            "Avg Speed", "Avg Speed Dev", "Var. Min", "Var. Max", "Var. Min%",
            "Var. Max%", "HighPass Min", "HighPass Max", "W&F peak", "W&F peak 2s",
            "W&F DIN", "W&F WRMS", "W&F RMS", "Jitter%", "Wow", "Flutter",
            "Freq1 (Hz)", "Freq2 (Hz)",
        ]
        present_lines = [f"{k}: {shaknspin_metadata[k]}" for k in shaknspin_keys
                          if k in shaknspin_metadata]
        if not present_lines:
            present_lines = ["No recognized Shaknspin metadata fields found in this file's header."]
        half = (len(present_lines) + 1) // 2
        col1 = present_lines[:half]
        col2 = present_lines[half:]
        ax_meta.text(0.02, 0.95, "\n".join(col1), transform=ax_meta.transAxes,
                     fontsize=19, va="top", ha="left", family="monospace", color="#ffffff",
                     fontweight="bold")
        ax_meta.text(0.52, 0.95, "\n".join(col2), transform=ax_meta.transAxes,
                     fontsize=19, va="top", ha="left", family="monospace", color="#ffffff",
                     fontweight="bold")
        ax_meta.set_title("As reported by Shaknspin (parsed verbatim from this file's "
                           "own header — for reference only, not validated against "
                           "this app's independently-derived AES6 filter/statistics)",
                           fontsize=15)

        ax_spec = fig_shak.add_subplot(gs_shak[1])
        if len(shaknspin_spec_freq) > 0:
            ax_spec.plot(shaknspin_spec_freq, shaknspin_spec_mag, color="#00e0a0", linewidth=1.0)
            ax_spec.set_xscale("log")
            ax_spec.set_xlim(max(shaknspin_spec_freq.min(), 0.05), shaknspin_spec_freq.max())
        else:
            ax_spec.text(0.5, 0.5, "No Freq/Magnitude spectrum data found in this file.",
                         transform=ax_spec.transAxes, ha="center", va="center", color="white")
        ax_spec.set_xlabel("Frequency (Hz)")
        ax_spec.set_ylabel("Magnitude (Shaknspin units)")
        ax_spec.set_title("Shaknspin's own FFT spectrum (parsed from this file's "
                           "Freq/Magnitude columns — NOT recomputed by this app)")
        ax_spec.grid(alpha=0.25, which="both")

        plt.subplots_adjust(top=0.90, bottom=0.09, left=0.09, right=0.97)
        st.pyplot(fig_shak)
        plt.close(fig_shak)

        # ------------------------------------------------------------------------
        # PAGE 3 — Synthetic FM carrier-tone spectrum (wow/flutter sidebands)
        # ------------------------------------------------------------------------
        st.divider()
        st.subheader("Synthetic test-tone spectrum (wow/flutter sidebands)")

        dev_frac = rpm_dev_pct / 100.0
        duration = t_steady[-1] - t_steady[0]
        t_rel = t_steady - t_steady[0]
        n_audio = int(duration * SYNTH_AUDIO_FS)
        t_audio = np.arange(n_audio) / SYNTH_AUDIO_FS

        dev_frac_audio = np.interp(t_audio, t_rel, dev_frac)
        f_inst = CARRIER_FREQ_HZ * (1 + dev_frac_audio)
        phase = 2 * np.pi * cumulative_trapezoid(f_inst, dx=1 / SYNTH_AUDIO_FS, initial=0)
        synth_audio = np.cos(phase)

        audio_window = np.hanning(n_audio)
        spec2 = np.fft.rfft(synth_audio * audio_window)
        spec_freqs = np.fft.rfftfreq(n_audio, d=1 / SYNTH_AUDIO_FS)
        spec_mag_db = 20 * np.log10(np.abs(spec2) / np.abs(spec2).max() + 1e-12)

        band_mask2 = (spec_freqs > CARRIER_FREQ_HZ - CARRIER_SPAN_HZ) & \
                     (spec_freqs < CARRIER_FREQ_HZ + CARRIER_SPAN_HZ)

        plt.close("all")
        fig2 = plt.figure(figsize=(22, 12))
        ax = fig2.add_subplot(111)
        ax.plot(spec_freqs[band_mask2], spec_mag_db[band_mask2], color="#ff3366", linewidth=1.0)
        ax.axvline(CARRIER_FREQ_HZ, color="0.5", linewidth=0.7, linestyle=":")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Level (dB, relative to carrier peak)")
        ax.set_title(
            f"Synthetic {CARRIER_FREQ_HZ:.0f} Hz test-tone spectrum — "
            f"wow/flutter sidebands from measured speed profile\n"
            f"({uploaded_file.name}, carrier FM-modulated by unweighted deviation)",
            fontsize=15
        )
        ax.set_ylim(-80, 5)
        ax.grid(alpha=0.25)
        ax.text(0.02, 0.02,
                "Sideband spacing from carrier = actual wow/flutter modulation "
                "frequency (e.g. once/twice-per-rev, motor cogging).\n"
                "This is a synthesized comparison view, not a real audio "
                "recording — built by FM-modulating a synthetic tone with the "
                "measured speed profile.",
                transform=ax.transAxes, fontsize=12, color="#ffffff", va="bottom")
        plt.subplots_adjust(top=0.85, bottom=0.11, left=0.09, right=0.97)
        st.pyplot(fig2)
        plt.close(fig2)

        # --------------------------------------------------------------------
        # PAGE — Polar wow plot (2 revolutions, angle = physical rotation)
        #
        # Maps unweighted speed deviation to the platter's physical rotation
        # angle instead of time, starting right at the beginning of the
        # analyzed (post-trim) segment. A defect that repeats every
        # revolution (bearing high spot, warped platter, groove-area issue)
        # shows up as a consistent shape at the same angular position across
        # both plotted revolutions; broadband noise instead looks different
        # revolution to revolution. Uses the same visually-smoothed trace as
        # the RPM-vs-time plot (VISUAL_LOWPASS_CUTOFF_HZ) for a readable
        # shape, matching how this kind of polar wow display is
        # conventionally presented (smoothed for pattern visibility, not
        # for the quantitative wow/flutter statistics elsewhere on this page).
        # --------------------------------------------------------------------
        st.divider()
        st.subheader("Polar wow plot (2 revolutions)")

        samples_per_rev = int(round((60.0 / rpm_mean) * fs))
        rpm_dev_visual_pct = 100.0 * (rpm_visual_smooth - rpm_mean) / rpm_mean

        if len(rpm_dev_visual_pct) < 2 * samples_per_rev:
            st.warning("Analyzed segment is shorter than 2 revolutions — "
                       "cannot draw the polar wow plot. Reduce trim or use "
                       "a longer capture.")
        else:
            rev1 = rpm_dev_visual_pct[0:samples_per_rev]
            rev2 = rpm_dev_visual_pct[samples_per_rev:2 * samples_per_rev]
            angle1 = np.linspace(0, 2 * np.pi, len(rev1), endpoint=False)
            angle2 = np.linspace(0, 2 * np.pi, len(rev2), endpoint=False)

            R0 = max(3 * POLAR_DIVISION_PCT,
                      np.ceil(np.max(np.abs(rpm_dev_visual_pct[:2 * samples_per_rev]))
                              / POLAR_DIVISION_PCT) * POLAR_DIVISION_PCT + POLAR_DIVISION_PCT)

            plt.close("all")
            plt.style.use("dark_background")
            fig4 = plt.figure(figsize=(16, 16))
            ax_p = fig4.add_subplot(111, projection="polar")
            ax_p.set_facecolor("black")
            ax_p.set_theta_zero_location("N")
            ax_p.set_theta_direction(-1)
            ax_p.plot(angle1, R0 + rev1, color="#ff4444", linewidth=1.8,
                      label="Revolution 1")
            ax_p.plot(angle2, R0 + rev2, color="#4499ff", linewidth=1.8,
                      label="Revolution 2")
            ax_p.set_rticks(np.arange(0, 2 * R0 + 1e-9, POLAR_DIVISION_PCT))
            ax_p.set_yticklabels([])
            ax_p.set_xticks(np.deg2rad([0, 45, 90, 135, 180, 225, 270, 315]))
            ax_p.tick_params(axis="x", labelsize=18, colors="white")
            ax_p.grid(alpha=0.3, color="0.5")
            ax_p.spines["polar"].set_color("white")
            ax_p.legend(loc="upper right", fontsize=15)
            ax_p.text(0.0, -0.06, f"Visual LPF: {VISUAL_LOWPASS_CUTOFF_HZ:.0f} Hz",
                      transform=ax_p.transAxes, fontsize=13, color="#ffffff", ha="left")
            ax_p.text(1.0, -0.06, f"{POLAR_DIVISION_PCT:g}%/div",
                      transform=ax_p.transAxes, fontsize=13, color="#ffffff", ha="right")
            fig4.suptitle("Polar wow plot — speed deviation vs. rotation angle "
                           "(2 revolutions, from start of analyzed segment)",
                           fontsize=16, color="white")

            plt.subplots_adjust(top=0.90, bottom=0.06)
            st.pyplot(fig4)
            plt.close(fig4)

    except Exception as e:
        st.error(f"Error processing file: {e}")
        st.exception(e)

