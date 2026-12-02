"""Audio loading, validation, mono conversion, and sample-rate normalization."""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from math import gcd


def load_audio(path: str | Path, target_sample_rate: int = 22050) -> tuple[np.ndarray, int]:
    """Read a WAV file, convert channels to mono, and resample to the target rate."""
    audio_path = Path(path)
    if not audio_path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {audio_path}")
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate must be positive")

    try:
        audio, sample_rate = sf.read(audio_path, dtype="float32", always_2d=False)
    except (OSError, RuntimeError, sf.SoundFileError) as exc:
        raise ValueError(f"Could not read audio file {audio_path}: {exc}") from exc

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Audio contains NaN or infinite samples: {audio_path}")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    elif audio.ndim != 1:
        raise ValueError(f"Expected mono or multi-channel audio, got shape {audio.shape}")

    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate != target_sample_rate:
        divisor = gcd(int(sample_rate), int(target_sample_rate))
        audio = resample_poly(
            audio,
            target_sample_rate // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)

    if audio.size == 0:
        raise ValueError(f"Audio became empty after resampling: {audio_path}")
    return audio, target_sample_rate
