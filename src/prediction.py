"""File and optional microphone prediction."""

import tempfile
import wave
from pathlib import Path

import numpy as np

from .feature_extraction import extract_file_features
from .hmm_model import MODEL_KINDS, load_model_bundle
from .training import DEFAULT_LABELS


def predict_file(
    file_path: str | Path,
    kind: str = "gmm_hmm",
    models_root: str | Path = "models",
    labels: tuple[str, ...] = DEFAULT_LABELS,
) -> tuple[str, dict[str, float]]:
    """Score one WAV against the saved class-conditional models."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    bundles = {
        label: load_model_bundle(kind, label, root=models_root) for label in labels
    }
    config = bundles[labels[0]]["config"]
    features = extract_file_features(
        str(file_path),
        n_mfcc=config["n_mfcc"],
        frame_length_ms=config["frame_length_ms"],
        frame_shift_ms=config["frame_shift_ms"],
    )
    scores = {
        label: float(bundles[label]["model"].score(features)) for label in labels
    }
    prediction = max(scores, key=scores.get)
    return prediction, scores


def predict_microphone(
    kind: str = "gmm_hmm",
    models_root: str | Path = "models",
    duration_seconds: float = 2.0,
) -> tuple[str, dict[str, float]]:
    """Record mono audio through PyAudio if installed, then predict the WAV."""
    if duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive")
    try:
        import pyaudio
    except ImportError as exc:
        raise RuntimeError(
            "Microphone prediction requires PyAudio. Install it separately using "
            "'python -m pip install -r requirements-microphone.txt'."
        ) from exc

    sample_rate = 22050
    chunk_size = 1024
    audio_interface = pyaudio.PyAudio()
    stream = None
    temporary_path: str | None = None
    try:
        try:
            stream = audio_interface.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=sample_rate,
                input=True,
                frames_per_buffer=chunk_size,
            )
            print(f"Recording for {duration_seconds:g} seconds...")
            chunks = [
                stream.read(chunk_size, exception_on_overflow=False)
                for _ in range(int(np.ceil(sample_rate * duration_seconds / chunk_size)))
            ]
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
                temporary_path = temporary.name
            with wave.open(temporary_path, "wb") as output:
                output.setnchannels(1)
                output.setsampwidth(audio_interface.get_sample_size(pyaudio.paInt16))
                output.setframerate(sample_rate)
                output.writeframes(b"".join(chunks))
        finally:
            try:
                if stream is not None:
                    stream.stop_stream()
                    stream.close()
            finally:
                audio_interface.terminate()

        if temporary_path is None:
            raise RuntimeError("Microphone recording did not produce an audio file")
        return predict_file(temporary_path, kind=kind, models_root=models_root)
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)
