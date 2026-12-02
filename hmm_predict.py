
"""Compatibility prediction script with optional lazy-loaded microphone support."""

import argparse

from src.prediction import predict_file, predict_microphone


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("gaussian_hmm", "gmm_hmm"), default="gmm_hmm")
    parser.add_argument("--file", help="WAV file to classify")
    parser.add_argument("--microphone", action="store_true", help="Record from a microphone")
    args = parser.parse_args()
    if args.microphone:
        result, scores = predict_microphone(kind=args.kind)
    elif args.file:
        result, scores = predict_file(args.file, kind=args.kind)
    else:
        parser.error("Provide --file WAV_PATH or --microphone")
    print(f"Prediction: {result}")
    print("Log-likelihood:", scores)


