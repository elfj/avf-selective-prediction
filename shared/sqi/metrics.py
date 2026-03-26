"""
Signal Quality Index (SQI) metrics for AVF sound recordings.

Computes four metrics per WAV file:
  1. SNR        — signal-to-noise ratio (dB), envelope-based
  2. Periodicity — autocorrelation peak (0-1), detects heartbeat regularity
  3. RMS Energy  — root-mean-square amplitude
  4. Spectral Entropy — normalized Shannon entropy of power spectrum (0-1)

Higher SNR + higher periodicity = likely real physiological signal.
High spectral entropy + low periodicity = likely noise/equipment failure.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sig
from scipy.stats import entropy


def compute_snr(audio: np.ndarray, sr: int, frame_ms: int = 50) -> float:
    """Envelope-based SNR estimation.

    Splits signal into short frames, computes RMS per frame,
    then estimates SNR = 20 * log10(rms_signal / rms_noise).
    Top 20% frames → signal; bottom 20% → noise.
    """
    frame_len = int(sr * frame_ms / 1000)
    n_frames = len(audio) // frame_len
    if n_frames < 5:
        return 0.0

    frames = audio[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    sorted_rms = np.sort(rms)
    n20 = max(1, n_frames // 5)

    noise_rms = np.mean(sorted_rms[:n20])
    signal_rms = np.mean(sorted_rms[-n20:])

    if noise_rms < 1e-10:
        return 60.0  # effectively infinite SNR
    return 20.0 * np.log10(signal_rms / noise_rms)


def compute_periodicity(audio: np.ndarray, sr: int,
                        bpm_range: tuple[int, int] = (40, 200)) -> float:
    """Autocorrelation-based periodicity (heartbeat detection).

    Computes normalized autocorrelation of the signal envelope,
    then finds the peak within the expected heartbeat lag range.
    Returns value in [0, 1]; higher = more periodic.
    """
    # Bandpass 1-20 Hz envelope
    nyq = sr / 2
    lo, hi = 1.0 / nyq, min(20.0 / nyq, 0.99)
    if lo >= hi:
        return 0.0
    sos = sig.butter(4, [lo, hi], btype='band', output='sos')
    env = np.abs(sig.sosfilt(sos, audio.astype(np.float64)))

    # Normalize
    env = env - np.mean(env)
    std = np.std(env)
    if std < 1e-10:
        return 0.0
    env = env / std

    # Autocorrelation via FFT
    n = len(env)
    fft_size = 2 ** int(np.ceil(np.log2(2 * n)))
    fft_env = np.fft.rfft(env, n=fft_size)
    acf = np.fft.irfft(fft_env * np.conj(fft_env))[:n]
    acf = acf / acf[0]  # normalize

    # Search within heartbeat range
    min_lag = int(sr * 60 / bpm_range[1])  # fastest HR
    max_lag = int(sr * 60 / bpm_range[0])  # slowest HR
    max_lag = min(max_lag, n - 1)

    if min_lag >= max_lag:
        return 0.0

    search = acf[min_lag:max_lag + 1]
    peak_val = np.max(search)
    return float(max(0.0, peak_val))


def compute_rms(audio: np.ndarray) -> float:
    """Root-mean-square amplitude."""
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def compute_spectral_entropy(audio: np.ndarray, sr: int,
                             n_fft: int = 1024) -> float:
    """Normalized spectral entropy (0 = pure tone, 1 = white noise).

    Uses Welch's method to estimate PSD, then computes Shannon entropy.
    """
    freqs, psd = sig.welch(audio.astype(np.float64), fs=sr,
                           nperseg=min(n_fft, len(audio)),
                           noverlap=min(n_fft // 2, len(audio) // 2))
    # Normalize to probability distribution
    psd_sum = np.sum(psd)
    if psd_sum < 1e-20:
        return 1.0  # no energy = maximum uncertainty
    psd_norm = psd / psd_sum

    # Shannon entropy, normalized by max possible (log2 of num bins)
    n_bins = len(psd_norm)
    if n_bins <= 1:
        return 0.0
    h = entropy(psd_norm, base=2)
    h_max = np.log2(n_bins)
    return float(h / h_max)


def compute_all_metrics(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute all SQI metrics for one audio signal.

    Args:
        audio: 1D float array (normalized to [-1, 1] recommended)
        sr: sample rate in Hz

    Returns:
        Dict with keys: snr, periodicity, rms, spectral_entropy
    """
    return {
        "snr": compute_snr(audio, sr),
        "periodicity": compute_periodicity(audio, sr),
        "rms": compute_rms(audio),
        "spectral_entropy": compute_spectral_entropy(audio, sr),
    }


def sqi_pass(metrics: dict[str, float],
             snr_min: float = 5.0,
             periodicity_min: float = 0.10,
             rms_min: float = 0.001) -> bool:
    """Determine if a recording passes SQI criteria.

    A file passes if it has:
    - Sufficient SNR (signal stands out from noise floor)
    - Detectable heartbeat periodicity
    - Non-negligible energy (not silent)

    Spectral entropy is informational but not used for pass/fail
    since both normal and stenotic sounds can have varied entropy.
    """
    return (metrics["snr"] >= snr_min
            and metrics["periodicity"] >= periodicity_min
            and metrics["rms"] >= rms_min)
