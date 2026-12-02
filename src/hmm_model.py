"""GaussianHMM and GMMHMM construction and model persistence."""

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from hmmlearn.hmm import GMMHMM, GaussianHMM


MODEL_KINDS = ("gaussian_hmm", "gmm_hmm")


def _left_to_right_probabilities(n_states: int) -> tuple[np.ndarray, np.ndarray]:
    if n_states < 2:
        raise ValueError("n_states must be at least 2")
    start_probability = np.zeros(n_states, dtype=np.float64)
    start_probability[0] = 1.0
    transitions = np.zeros((n_states, n_states), dtype=np.float64)
    for state in range(n_states - 1):
        transitions[state, state] = 0.6
        transitions[state, state + 1] = 0.4
    transitions[-1, -1] = 1.0
    return start_probability, transitions


def create_hmm(
    kind: str,
    n_states: int = 5,
    n_mixtures: int = 2,
    covariance_type: str = "diag",
    n_iter: int = 100,
    random_state: int = 42,
) -> GaussianHMM | GMMHMM:
    """Create an hmmlearn model with shared left-to-right initialization."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    if covariance_type not in {"spherical", "diag", "full", "tied"}:
        raise ValueError("Unsupported covariance_type")
    start_probability, transitions = _left_to_right_probabilities(n_states)
    common = dict(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        tol=1e-2,
        min_covar=1e-3,
        random_state=random_state,
        params="stmc" if kind == "gaussian_hmm" else "stmcw",
        startprob_prior=1.0,
        transmat_prior=1.0,
        init_params="mc" if kind == "gaussian_hmm" else "mcw",
        verbose=False,
    )
    if kind == "gaussian_hmm":
        model = GaussianHMM(**common)
    else:
        if n_mixtures < 1:
            raise ValueError("n_mixtures must be at least 1")
        model = GMMHMM(n_mix=n_mixtures, **common)
    model.startprob_ = start_probability
    model.transmat_ = transitions
    return model


def model_directory(kind: str, root: str | Path = "models") -> Path:
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    return Path(root) / kind


def save_model_bundle(
    kind: str,
    label: str,
    model: GaussianHMM | GMMHMM,
    config: dict[str, Any],
    history: list[float],
    root: str | Path = "models",
) -> Path:
    directory = model_directory(kind, root)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"model_{label}.pkl"
    bundle = {
        "kind": kind,
        "label": label,
        "model": model,
        "config": config,
        "log_likelihood_history": history,
    }
    with destination.open("wb") as stream:
        pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return destination


def load_model_bundle(
    kind: str, label: str, root: str | Path = "models"
) -> dict[str, Any]:
    path = model_directory(kind, root) / f"model_{label}.pkl"
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")
    # Pickle is only appropriate for model files created by this project.
    with path.open("rb") as stream:
        bundle = pickle.load(stream)
    if bundle.get("kind") != kind or bundle.get("label") != label:
        raise ValueError(f"Model metadata does not match expected kind/label: {path}")
    return bundle
