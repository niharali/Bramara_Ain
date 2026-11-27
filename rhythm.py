"""Derive short-window ventricular rhythm descriptors from 100 Hz 12-lead ECG."""
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt

RATE = 100
QRS_BAND = butter(2, (5, 18), btype="bandpass", fs=RATE, output="sos")
LEAD_INDICES = (1, 6, 10)  # II, V1 and V5 in benchmark canonical order.
LEAD_FEATURES = (
    "rpeaks", "rr_median_s", "rr_mad_s", "rr_sd_s", "rr_rmssd_s", "rr_cv",
    "rr_pnn50", "rr_diff_median_s", "turning_ratio", "lag_one_rr_corr",
    "qrs_envelope_p95_to_p50", "range_rr_s",
)


def lead_rhythm(voltage):
    filtered = sosfiltfilt(QRS_BAND, voltage)
    derivative = np.diff(filtered, prepend=filtered[0])
    envelope = uniform_filter1d(derivative**2, size=12, mode="nearest")
    median = np.median(envelope)
    q95 = np.quantile(envelope, 0.95)
    if q95 <= 1e-12:
        return np.full(len(LEAD_FEATURES), np.nan)
    peak_indices, _ = find_peaks(
        envelope, distance=28, height=median + 0.10 * (q95 - median),
        prominence=0.14 * (q95 - median),
    )
    peak_indices = peak_indices[(peak_indices >= 10) & (peak_indices < len(voltage) - 10)]
    r_peaks = np.array([
        position - 9 + np.argmax(np.abs(filtered[position - 9:position + 10]))
        for position in peak_indices
    ])
    rr = np.diff(r_peaks) / RATE
    rr = rr[(rr >= 0.28) & (rr <= 2.5)]
    qrs_quality = np.log1p(q95 / max(median, 1e-12))
    if len(rr) < 3:
        values = np.full(len(LEAD_FEATURES), np.nan)
        values[0], values[-2] = len(r_peaks), qrs_quality
        return values
    difference = np.diff(rr)
    typical = np.median(rr)
    deviation = np.std(rr)
    previous, following = rr[:-1], rr[1:]
    correlation = (
        np.corrcoef(previous, following)[0, 1]
        if np.std(previous) > 0 and np.std(following) > 0 else 0.0
    )
    return np.array([
        len(r_peaks), typical, np.median(np.abs(rr - typical)), deviation,
        np.sqrt(np.mean(difference**2)), deviation / np.mean(rr),
        np.mean(np.abs(difference) >= 0.05), np.median(np.abs(difference)),
        np.mean(difference[:-1] * difference[1:] < 0), correlation,
        qrs_quality, np.ptp(rr),
    ])


def rhythm_features(signal):
    if signal.shape != (1000, 12) or not np.isfinite(signal).all():
        raise ValueError("Expected 1000 finite samples for each of twelve leads")
    lead_summaries = np.vstack([lead_rhythm(signal[:, i]) for i in LEAD_INDICES])
    # Preserve uncertainty about detection by passing lead disagreement and missing values.
    consensus, spread = [], []
    for column in lead_summaries.T:
        valid = column[np.isfinite(column)]
        consensus.append(np.median(valid) if len(valid) else np.nan)
        spread.append(np.ptp(valid) if len(valid) else np.nan)
    return np.r_[lead_summaries.ravel(), consensus, spread]
