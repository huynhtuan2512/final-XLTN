"""Explicit MFCC and temporal-derivative feature extraction."""

import numpy as np
from scipy.fft import dct

from .preprocessing import load_audio


def _hz_to_mel(frequency: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filter_bank(
    sample_rate: int,
    n_fft: int,
    n_filters: int,
    low_frequency: float,
    high_frequency: float,
) -> np.ndarray:
    """Build triangular filters whose center frequencies are spaced in Mel."""
    if n_filters <= 0 or not 0 <= low_frequency < high_frequency <= sample_rate / 2:
        raise ValueError("Invalid Mel filter-bank configuration")
    mel_points = np.linspace(
        _hz_to_mel(low_frequency), _hz_to_mel(high_frequency), n_filters + 2
    )
    bins = np.floor((n_fft + 1) * _mel_to_hz(mel_points) / sample_rate).astype(int)
    bank = np.zeros((n_filters, n_fft // 2 + 1), dtype=np.float64)
    for index in range(n_filters):
        left, center, right = bins[index : index + 3]
        center = max(center, left + 1)
        right = max(right, center + 1)
        for bin_index in range(left, min(center, bank.shape[1])):
            bank[index, bin_index] = (bin_index - left) / (center - left)
        for bin_index in range(center, min(right, bank.shape[1])):
            bank[index, bin_index] = (right - bin_index) / (right - center)
    return bank


def _delta(features: np.ndarray, width: int = 2) -> np.ndarray:
    """Estimate temporal derivatives using the standard regression window."""
    if width <= 0:
        raise ValueError("delta width must be positive")
    padded = np.pad(features, ((width, width), (0, 0)), mode="edge")
    denominator = 2.0 * sum(offset * offset for offset in range(1, width + 1))
    result = np.zeros_like(features)
    for offset in range(1, width + 1):
        result += offset * (
            padded[width + offset : width + offset + len(features)]
            - padded[width - offset : width - offset + len(features)]
        )
    return result / denominator


def extract_mfcc(
    audio: np.ndarray,
    sample_rate: int,
    n_mfcc: int = 13,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    n_mels: int = 40,
    preemphasis: float = 0.97,
    include_deltas: bool = True,
) -> np.ndarray:
    """Return frame-major MFCC features, optionally concatenated with delta terms.

    The implementation performs pre-emphasis, framing, Hamming windowing,
    power-spectrum calculation, Mel filtering, log compression, and DCT.
    """
    signal = np.asarray(audio, dtype=np.float64)
    if signal.ndim != 1 or signal.size == 0:
        raise ValueError("audio must be a non-empty mono signal")
    if sample_rate <= 0 or not np.isfinite(signal).all():
        raise ValueError("sample_rate must be positive and audio samples finite")
    if n_mfcc <= 0 or n_mfcc > n_mels:
        raise ValueError("n_mfcc must be positive and no greater than n_mels")
    if frame_length_ms <= 0 or frame_shift_ms <= 0:
        raise ValueError("frame length and frame shift must be positive")
    if not 0.0 <= preemphasis < 1.0:
        raise ValueError("preemphasis must be in [0, 1)")

    frame_length = max(1, int(round(sample_rate * frame_length_ms / 1000.0)))
    frame_shift = max(1, int(round(sample_rate * frame_shift_ms / 1000.0)))

    # Pre-emphasis reduces spectral tilt before short-time analysis.
    emphasized = np.concatenate(
        (signal[:1], signal[1:] - preemphasis * signal[:-1])
    )

    # Zero-pad short clips and the final partial frame so every frame is full.
    if emphasized.size < frame_length:
        frame_count = 1
    else:
        frame_count = 1 + int(np.ceil((emphasized.size - frame_length) / frame_shift))
    required_length = (frame_count - 1) * frame_shift + frame_length
    padded = np.pad(emphasized, (0, max(0, required_length - emphasized.size)))
    starts = np.arange(frame_count) * frame_shift
    frames = np.stack([padded[start : start + frame_length] for start in starts])

    # A power-of-two FFT is efficient; Hamming limits spectral leakage.
    n_fft = 1 << (frame_length - 1).bit_length()
    windowed = frames * np.hamming(frame_length)
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    power_spectrum = np.square(np.abs(spectrum)) / n_fft

    filters = _mel_filter_bank(
        sample_rate, n_fft, n_mels, 0.0, sample_rate / 2.0
    )
    mel_energy = power_spectrum @ filters.T
    log_mel_energy = np.log(np.maximum(mel_energy, np.finfo(np.float64).tiny))
    cepstra = dct(log_mel_energy, type=2, axis=1, norm="ortho")[:, :n_mfcc]

    # Cepstral mean normalization reduces channel and recording-level offsets.
    cepstra -= cepstra.mean(axis=0, keepdims=True)
    if not include_deltas:
        return cepstra.astype(np.float32)
    delta = _delta(cepstra)
    delta_delta = _delta(delta)
    return np.concatenate((cepstra, delta, delta_delta), axis=1).astype(np.float32)


def extract_file_features(
    path: str,
    n_mfcc: int = 13,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    include_deltas: bool = True,
    target_sample_rate: int = 22050,
) -> np.ndarray:
    """Load a recording and calculate MFCC features with the shared settings."""
    audio, sample_rate = load_audio(path, target_sample_rate=target_sample_rate)
    return extract_mfcc(
        audio,
        sample_rate,
        n_mfcc=n_mfcc,
        frame_length_ms=frame_length_ms,
        frame_shift_ms=frame_shift_ms,
        include_deltas=include_deltas,
    )
