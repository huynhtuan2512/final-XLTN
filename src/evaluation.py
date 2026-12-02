"""Shared-split evaluation and visual/text reports for speech classifiers."""

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .hmm_model import MODEL_KINDS, load_model_bundle


def _write_confusion_matrix(
    matrix: np.ndarray, labels: list[str], kind: str, result_root: Path
) -> None:
    directory = result_root / "confusion_matrix"
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / f"{kind}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true/predicted", *labels])
        for label, row in zip(labels, matrix):
            writer.writerow([label, *row.tolist()])

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thực",
        title=f"Confusion matrix - {kind}",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{kind}.png", dpi=150)
    plt.close(figure)


def _write_reports(
    kind: str,
    labels: list[str],
    y_true: list[str],
    y_pred: list[str],
    result_root: Path,
) -> dict[str, Any]:
    report_dir = result_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {
        "model": kind,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, target_names=labels, zero_division=0
        ),
        "test_samples": len(y_true),
    }
    (report_dir / f"{kind}.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (report_dir / f"{kind}.txt").write_text(
        metrics["classification_report"], encoding="utf-8"
    )
    _write_confusion_matrix(
        confusion_matrix(y_true, y_pred, labels=labels), labels, kind, result_root
    )
    return metrics


def evaluate_prepared_models(
    kinds: list[str],
    labels: list[str],
    test_items: list[tuple[str, np.ndarray]],
    result_root: str | Path = "results",
    models_root: str | Path = "models",
) -> dict[str, dict[str, Any]]:
    """Evaluate models against identical precomputed test utterances."""
    if not kinds or any(kind not in MODEL_KINDS for kind in kinds):
        raise ValueError(f"kinds must contain values from {MODEL_KINDS}")
    results: dict[str, dict[str, Any]] = {}
    root = Path(result_root)
    for kind in kinds:
        previous_report = root / "reports" / f"{kind}.json"
        previous_metrics: dict[str, Any] = {}
        if previous_report.is_file():
            previous_metrics = json.loads(previous_report.read_text(encoding="utf-8"))
        bundles = {
            label: load_model_bundle(kind, label, root=models_root) for label in labels
        }
        y_true: list[str] = []
        y_pred: list[str] = []
        start = time.perf_counter()
        for true_label, features in test_items:
            scores = [
                bundles[label]["model"].score(features) for label in labels
            ]
            y_true.append(true_label)
            y_pred.append(labels[int(np.argmax(scores))])
        prediction_seconds = time.perf_counter() - start
        metrics = _write_reports(kind, labels, y_true, y_pred, root)
        metrics["prediction_seconds"] = prediction_seconds
        metrics["prediction_ms_per_utterance"] = (
            1000.0 * prediction_seconds / max(1, len(test_items))
        )
        for field in ("training_seconds", "speaker_split_note"):
            if field in previous_metrics:
                metrics[field] = previous_metrics[field]
        results[kind] = metrics
        (root / "reports" / f"{kind}.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return results


def write_comparison(
    results: dict[str, dict[str, Any]], result_root: str | Path = "results"
) -> Path:
    """Write side-by-side classification and timing metrics to CSV."""
    report_dir = Path(result_root) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "model_comparison.csv"
    fields = [
        "model",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "training_seconds",
        "prediction_seconds",
        "prediction_ms_per_utterance",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for kind in MODEL_KINDS:
            if kind in results:
                writer.writerow({field: results[kind].get(field, "") for field in fields})
    return path
