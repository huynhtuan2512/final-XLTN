"""Backward-compatible interface for the original preprocessing module."""

from src.feature_extraction import extract_file_features


def get_mfcc(
    file_path,
    n_mfcc=13,
    frame_length_ms=25.0,
    frame_shift_ms=10.0,
    include_deltas=True,
):
    """Return one row per frame, preserving the old get_mfcc entry point."""
    return extract_file_features(
        file_path,
        n_mfcc=n_mfcc,
        frame_length_ms=frame_length_ms,
        frame_shift_ms=frame_shift_ms,
        include_deltas=include_deltas,
    )
