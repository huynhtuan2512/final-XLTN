"""Focused tests use only the real WAV files already included in datasets/."""

import unittest
from pathlib import Path

import numpy as np

from src.feature_extraction import extract_file_features, extract_mfcc
from src.gmm_model import GaussianMixtureEM
from src.preprocessing import load_audio


ROOT = Path(__file__).resolve().parents[1]


class AudioAndFeatureTests(unittest.TestCase):
    def test_existing_recording_is_mono_resampled_and_finite(self):
        source = next((ROOT / "datasets" / "khong").glob("*.wav"))
        audio, sample_rate = load_audio(source)
        self.assertEqual(sample_rate, 22050)
        self.assertEqual(audio.ndim, 1)
        self.assertGreater(audio.size, 0)
        self.assertTrue(np.isfinite(audio).all())

    def test_mfcc_dimension_and_short_audio_handling(self):
        source = next((ROOT / "datasets" / "cothe").glob("*.wav"))
        features = extract_file_features(source, n_mfcc=13, include_deltas=True)
        static = extract_file_features(source, n_mfcc=13, include_deltas=False)
        self.assertEqual(features.shape[1], 39)
        self.assertEqual(static.shape[1], 13)
        self.assertEqual(features.shape[0], static.shape[0])
        self.assertTrue(np.isfinite(features).all())

        one_frame = extract_mfcc(np.array([0.1, -0.1]), 22050, n_mfcc=3, n_mels=8)
        self.assertEqual(one_frame.shape, (1, 9))

    def test_invalid_audio_path_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            load_audio(ROOT / "datasets" / "missing.wav")


class GaussianMixtureEMTests(unittest.TestCase):
    def test_em_learns_from_real_mfcc_frames_and_reports_likelihood(self):
        source = next((ROOT / "datasets" / "nhung").glob("*.wav"))
        observations = extract_file_features(source)[:24].astype(np.float64)
        model = GaussianMixtureEM(
            n_components=2,
            covariance_type="diag",
            max_iter=20,
            random_state=7,
        ).fit(observations)
        self.assertAlmostEqual(float(model.weights_.sum()), 1.0, places=6)
        self.assertEqual(model.means_.shape, (2, observations.shape[1]))
        self.assertTrue(np.isfinite(model.log_likelihood_history_).all())
        self.assertEqual(model.score_samples(observations).shape, (len(observations),))


if __name__ == "__main__":
    unittest.main()
