"""
Beat segmentation for AVF sound recordings.

Pipeline: WAV → bandpass 25-200Hz → Hilbert envelope → peak detection
          → 500ms fixed-window extraction → amplitude normalization

Compatible with original MATLAB singlebeat format:
  (2001 samples, 2 cols) at 4000 Hz, col0=signal[-1,1], col1=time
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sig
from scipy.signal import hilbert


# ─── Constants matching original MATLAB pipeline ─────────────────────
BEAT_DURATION_S = 0.5       # 500 ms per beat
SAMPLE_RATE = 4000          # Hz
BEAT_SAMPLES = int(BEAT_DURATION_S * SAMPLE_RATE) + 1  # 2001 samples


def bandpass_filter(audio: np.ndarray, sr: int,
                    low: float = 25.0, high: float = 200.0,
                    order: int = 4) -> np.ndarray:
    """Butterworth bandpass filter.

    Default 25-200 Hz matches the original research methodology.
    """
    nyq = sr / 2.0
    lo = low / nyq
    hi = high / nyq
    # Clamp to valid range
    lo = max(lo, 0.001)
    hi = min(hi, 0.999)
    if lo >= hi:
        return audio
    sos = sig.butter(order, [lo, hi], btype="band", output="sos")
    return sig.sosfiltfilt(sos, audio.astype(np.float64))


def compute_envelope(audio: np.ndarray, sr: int,
                     smooth_ms: float = 20.0) -> np.ndarray:
    """Compute signal envelope via Hilbert transform + smoothing."""
    analytic = hilbert(audio)
    env = np.abs(analytic)

    # Smooth with moving average
    smooth_samples = max(1, int(sr * smooth_ms / 1000))
    if smooth_samples > 1:
        kernel = np.ones(smooth_samples) / smooth_samples
        env = np.convolve(env, kernel, mode="same")

    return env


def detect_peaks(envelope: np.ndarray, sr: int,
                 bpm_range: tuple[int, int] = (40, 200),
                 min_prominence_ratio: float = 0.3) -> np.ndarray:
    """Detect systolic peaks in the envelope.

    Args:
        envelope: signal envelope
        sr: sample rate
        bpm_range: expected heart rate range
        min_prominence_ratio: minimum peak prominence as fraction of
                              (max - median) envelope

    Returns:
        Array of peak sample indices
    """
    # Min distance between peaks (based on max HR)
    min_distance = int(sr * 60 / bpm_range[1])  # samples for fastest HR

    # Prominence threshold
    env_range = np.max(envelope) - np.median(envelope)
    if env_range < 1e-10:
        return np.array([], dtype=int)

    min_prominence = env_range * min_prominence_ratio

    peaks, properties = sig.find_peaks(
        envelope,
        distance=min_distance,
        prominence=min_prominence,
    )

    return peaks


def extract_beats(audio: np.ndarray, sr: int, peaks: np.ndarray,
                  beat_samples: int = BEAT_SAMPLES,
                  center: bool = True) -> list[dict]:
    """Extract fixed-length beat segments around detected peaks.

    Args:
        audio: filtered audio signal
        sr: sample rate
        peaks: peak indices
        beat_samples: number of samples per beat (2001 for 500ms@4kHz)
        center: if True, center beat on peak; if False, start from peak

    Returns:
        List of dicts with keys: signal, time, peak_idx, start_idx
    """
    beats = []
    n = len(audio)

    if center:
        half = beat_samples // 2
    else:
        half = 0

    for peak in peaks:
        if center:
            start = peak - half
            end = start + beat_samples
        else:
            start = peak
            end = start + beat_samples

        # Skip if out of bounds
        if start < 0 or end > n:
            continue

        segment = audio[start:end].copy()

        # Normalize to [-1, 1]
        max_abs = np.max(np.abs(segment))
        if max_abs > 1e-10:
            segment = segment / max_abs
        else:
            continue  # skip silent segments

        # Create time axis (in seconds, absolute position)
        time = np.arange(beat_samples) / sr + start / sr

        beats.append({
            "signal": segment,
            "time": time,
            "peak_idx": int(peak),
            "start_idx": int(start),
            "start_time": start / sr,
        })

    return beats


def segment_wav(audio: np.ndarray, sr: int,
                bp_low: float = 25.0, bp_high: float = 200.0,
                bpm_range: tuple[int, int] = (40, 200),
                prominence_ratio: float = 0.20,
                center: bool = True) -> dict:
    """Full segmentation pipeline for one WAV file.

    Args:
        audio: raw audio signal (1D float array)
        sr: sample rate
        bp_low, bp_high: bandpass filter range
        bpm_range: expected heart rate range
        prominence_ratio: peak detection sensitivity
        center: center beats on peaks

    Returns:
        Dict with keys:
          - beats: list of beat dicts
          - n_beats: number of extracted beats
          - filtered: bandpass-filtered signal
          - envelope: signal envelope
          - peaks: detected peak indices
          - estimated_hr: estimated heart rate (BPM)
    """
    # Step 1: Bandpass filter
    filtered = bandpass_filter(audio, sr, bp_low, bp_high)

    # Step 2: Compute envelope
    envelope = compute_envelope(filtered, sr)

    # Step 3: Detect peaks
    peaks = detect_peaks(envelope, sr, bpm_range, prominence_ratio)

    # Step 4: Extract beats from ORIGINAL (unfiltered) audio
    # Bandpass is only for peak detection; features need full spectrum
    beats = extract_beats(audio, sr, peaks, BEAT_SAMPLES, center)

    # Also extract filtered beats (for backward compatibility)
    beats_filtered = extract_beats(filtered, sr, peaks, BEAT_SAMPLES, center)

    # Estimate heart rate
    if len(peaks) >= 2:
        intervals = np.diff(peaks) / sr  # in seconds
        estimated_hr = 60.0 / np.median(intervals)
    else:
        estimated_hr = 0.0

    return {
        "beats": beats,
        "beats_filtered": beats_filtered,
        "n_beats": len(beats),
        "filtered": filtered,
        "envelope": envelope,
        "peaks": peaks,
        "estimated_hr": estimated_hr,
    }
