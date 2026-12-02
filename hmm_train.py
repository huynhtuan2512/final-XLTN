"""Compatibility script: train the GaussianHMM baseline."""

import argparse

from src.training import train_and_evaluate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("gaussian_hmm", "gmm_hmm"), default="gaussian_hmm")
    parser.add_argument("--states", type=int, default=5)
    parser.add_argument("--mixtures", type=int, default=2)
    parser.add_argument("--covariance-type", choices=("spherical", "diag", "full", "tied"), default="diag")
    args = parser.parse_args()
    train_and_evaluate(
        args.kind,
        n_states=args.states,
        n_mixtures=args.mixtures,
        covariance_type=args.covariance_type,
    )
