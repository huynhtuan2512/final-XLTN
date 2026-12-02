"""Dataset preparation and reproducible GaussianHMM/GMMHMM experiments."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split

from .evaluation import evaluate_prepared_models, write_comparison
from .feature_extraction import extract_file_features
from .hmm_model import MODEL_KINDS, create_hmm, load_model_bundle, save_model_bundle


DEFAULT_LABELS = ("cothe", "khong", "nhung")
DEFAULT_DATASET = Path("datasets")


def prepare_dataset(
    dataset_root: str | Path = DEFAULT_DATASET,
    labels: tuple[str, ...] = DEFAULT_LABELS,
    test_size: float = 0.25,
    random_state: int = 42,
    n_mfcc: int = 13,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    include_deltas: bool = True,
) -> tuple[list[tuple[str, np.ndarray]], list[tuple[str, np.ndarray]]]:
    """Extract all labeled WAVs and split utterances using stratified indices."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between zero and one")
    dataset_path = Path(dataset_root)
    items: list[tuple[str, np.ndarray]] = []
    for label in labels:
        folder = dataset_path / label
        if not folder.is_dir():
            raise FileNotFoundError(f"Dataset label directory not found: {folder}")
        audio_files = sorted(
            path for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() == ".wav"
        )
        if len(audio_files) < 2:
            raise ValueError(f"At least two WAV recordings are required for '{label}'")
        for audio_path in audio_files:
            features = extract_file_features(
                str(audio_path),
                n_mfcc=n_mfcc,
                frame_length_ms=frame_length_ms,
                frame_shift_ms=frame_shift_ms,
                include_deltas=include_deltas,
            )
            items.append((label, features))

    indices = np.arange(len(items))
    label_array = np.array([label for label, _ in items])
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=label_array,
    )
    return (
        [items[int(index)] for index in train_indices],
        [items[int(index)] for index in test_indices],
    )


def _fit_one_model(
    kind: str,
    label: str,
    sequences: list[np.ndarray],
    n_states: int,
    n_mixtures: int,
    covariance_type: str,
    n_iter: int,
    random_state: int,
) -> tuple[Any, list[float], float]:
    model = create_hmm(
        kind,
        n_states=n_states,
        n_mixtures=n_mixtures,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
    )
    lengths = [len(sequence) for sequence in sequences]
    if any(length < n_states for length in lengths):
        raise ValueError(
            f"An utterance for {label} has fewer frames than n_states={n_states}"
        )
    observations = np.concatenate(sequences, axis=0)
    started = time.perf_counter()
    model.fit(observations, lengths=lengths)
    elapsed = time.perf_counter() - started
    history = [float(value) for value in model.monitor_.history]
    return model, history, elapsed


def train_and_evaluate(
    kind: str,
    dataset_root: str | Path = DEFAULT_DATASET,
    models_root: str | Path = "models",
    result_root: str | Path = "results",
    labels: tuple[str, ...] = DEFAULT_LABELS,
    n_states: int = 5,
    n_mixtures: int = 2,
    covariance_type: str = "diag",
    n_iter: int = 100,
    random_state: int = 42,
    n_mfcc: int = 13,
    frame_length_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    test_size: float = 0.25,
) -> dict[str, Any]:
    """Train one model family, persist it, and evaluate on the fixed test split."""
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind must be one of {MODEL_KINDS}")
    train_items, test_items = prepare_dataset(
        dataset_root=dataset_root,
        labels=labels,
        test_size=test_size,
        random_state=random_state,
        n_mfcc=n_mfcc,
        frame_length_ms=frame_length_ms,
        frame_shift_ms=frame_shift_ms,
    )
    config = {
        "n_states": n_states,
        "n_mixtures": n_mixtures if kind == "gmm_hmm" else None,
        "covariance_type": covariance_type,
        "n_iter": n_iter,
        "random_state": random_state,
        "n_mfcc": n_mfcc,
        "frame_length_ms": frame_length_ms,
        "frame_shift_ms": frame_shift_ms,
        "test_size": test_size,
        "speaker_disjoint_split": False,
    }
    training_seconds = 0.0
    histories: dict[str, list[float]] = {}
    for label in labels:
        sequences = [features for item_label, features in train_items if item_label == label]
        model, history, elapsed = _fit_one_model(
            kind,
            label,
            sequences,
            n_states,
            n_mixtures if kind == "gmm_hmm" else 1,
            covariance_type,
            n_iter,
            random_state,
        )
        training_seconds += elapsed
        histories[label] = history
        save_model_bundle(kind, label, model, config, history, root=models_root)
        print(
            f"{label}: trained {kind}; {len(history)} EM iterations, "
            f"{elapsed:.2f}s, final log-likelihood={history[-1] if history else float('nan'):.3f}"
        )

    _save_training_history(kind, histories, result_root)
    results = evaluate_prepared_models(
        [kind], list(labels), test_items, result_root, models_root
    )
    result = results[kind]
    result["training_seconds"] = training_seconds
    result["test_samples"] = len(test_items)
    result["speaker_split_note"] = (
        "No speaker IDs are present in dataset metadata; split is stratified by WAV "
        "recording, so speaker-independent generalization cannot be claimed."
    )
    report_path = Path(result_root) / "reports" / f"{kind}.json"
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_comparison(results, result_root)
    print(result["classification_report"])
    print(
        f"Accuracy={result['accuracy']:.4f}; macro-F1={result['f1_macro']:.4f}; "
        f"training={training_seconds:.2f}s; prediction={result['prediction_seconds']:.3f}s"
    )
    return result


def _save_training_history(
    kind: str, histories: dict[str, list[float]], result_root: str | Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = Path(result_root) / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    for label, values in histories.items():
        if values:
            axis.plot(np.arange(1, len(values) + 1), values, marker=".", label=label)
    axis.set(
        xlabel="Vòng lặp EM (Baum-Welch)",
        ylabel="Log-likelihood",
        title=f"Log-likelihood trong huấn luyện - {kind}",
    )
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(plot_dir / f"{kind}_log_likelihood.png", dpi=150)
    plt.close(figure)


def evaluate_existing(
    kinds: list[str],
    dataset_root: str | Path = DEFAULT_DATASET,
    models_root: str | Path = "models",
    result_root: str | Path = "results",
    labels: tuple[str, ...] = DEFAULT_LABELS,
) -> dict[str, dict[str, Any]]:
    """Evaluate saved models using the same deterministic utterance split."""
    configs = {
        kind: load_model_bundle(kind, labels[0], root=models_root)["config"]
        for kind in kinds
    }
    relevant_keys = (
        "n_mfcc",
        "frame_length_ms",
        "frame_shift_ms",
        "test_size",
        "random_state",
    )
    reference = configs[kinds[0]]
    for kind, config in configs.items():
        if any(config[key] != reference[key] for key in relevant_keys):
            raise ValueError(
                f"Saved {kind} model was trained with a different feature/split "
                "configuration; retrain models before comparing."
            )
    _, test_items = prepare_dataset(
        dataset_root,
        labels=labels,
        test_size=reference["test_size"],
        random_state=reference["random_state"],
        n_mfcc=reference["n_mfcc"],
        frame_length_ms=reference["frame_length_ms"],
        frame_shift_ms=reference["frame_shift_ms"],
    )
    results = evaluate_prepared_models(
        kinds, list(labels), test_items, result_root, models_root
    )
    if len(kinds) > 1:
        write_comparison(results, result_root)
    return results
