"""
app.py — Turntable Speed & Wow/Flutter Analyzer (combined Streamlit app)

Thin dispatcher: presents a mode selector (Phyphox gyroscope data vs.
Shaknspin RPM CSV data) and delegates the actual analysis/plotting to the
matching sub-module. Each mode is fully self-contained in its own file:

    phyphox_mode.py   — Phyphox raw-gyroscope CSV analysis (~100 Hz data)
    shaknspin_mode.py — Shaknspin RPM-trace CSV analysis (~500 Hz data)

Both modes independently derive the same AES6-2008/DIN 45507/IEC 60386
weighting filter from scratch (see either module's docstring for the full
derivation) and report the same standard set of metrics: unweighted and
weighted 2S, JIS-style weighted RMS, and the AES6 Wow (0.5-6 Hz) / Flutter
(6-100 Hz) bands. Shaknspin mode additionally displays Shaknspin's own
reported values and its own FFT spectrum for direct comparison.

MEMORY: matplotlib figures are explicitly closed after every render, both
within each mode module and here on every mode switch — without this,
switching modes repeatedly (or re-running the same mode many times) would
accumulate unclosed figures in memory for the lifetime of the server
process, eventually stalling the app.

Deploy on Streamlit Community Cloud:
    1. Push this file + phyphox_mode.py + shaknspin_mode.py +
       requirements.txt to a GitHub repo
    2. share.streamlit.io -> New app -> point at this file (app.py)
"""

import matplotlib
matplotlib.use("Agg")  # headless backend — required for Streamlit Cloud
import matplotlib.pyplot as plt
import streamlit as st

import phyphox_mode
import shaknspin_mode

st.set_page_config(page_title="Turntable Speed & Wow/Flutter Analyzer",
                    layout="wide")

st.sidebar.title("Mode")
mode = st.sidebar.radio(
    "Data source",
    ["Phyphox (gyroscope, ~100 Hz)", "Shaknspin (RPM trace, ~500 Hz)"],
    help="Choose which kind of CSV you're uploading. Each mode has its own "
         "file format, sidebar controls, and output pages."
)
st.sidebar.divider()

# Close any figures left over from a previous mode/run before rendering the
# newly selected mode — prevents figures accumulating across mode switches.
plt.close("all")

if mode.startswith("Phyphox"):
    st.title("Phyphox Gyroscope Speed & Wow/Flutter Analyzer")
    phyphox_mode.render()
else:
    st.title("Shaknspin RPM Speed & Wow/Flutter Analyzer")
    shaknspin_mode.render()

# Final safety net: close anything the active mode's render() may have left
# open (e.g. if it errored out before reaching its own plt.close() calls).
plt.close("all")
