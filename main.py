"""Interactive menu for training and using Vietnamese word classifiers."""

from pathlib import Path

from src.evaluation import write_comparison
from src.hmm_model import MODEL_KINDS
from src.prediction import predict_file, predict_microphone
from src.training import evaluate_existing, train_and_evaluate


def _choose_model() -> str:
    print("1. GaussianHMM (baseline)")
    print("2. GMMHMM")
    choice = input("Chọn mô hình: ").strip()
    if choice == "1":
        return "gaussian_hmm"
    if choice == "2":
        return "gmm_hmm"
    raise ValueError("Lựa chọn mô hình không hợp lệ")


def _show_prediction(file_path: str | Path, kind: str) -> None:
    prediction, scores = predict_file(file_path, kind=kind)
    print(f"Dự đoán: {prediction}")
    print("Log-likelihood:", ", ".join(f"{label}={score:.3f}" for label, score in scores.items()))


def run_menu() -> None:
    while True:
        print(
            "\n=== Nhận dạng tiếng Việt bằng HMM ===\n"
            "1. Huấn luyện GaussianHMM\n"
            "2. Huấn luyện GMMHMM\n"
            "3. Nhận dạng file WAV\n"
            "4. Nhận dạng qua microphone (PyAudio tùy chọn)\n"
            "5. Đánh giá mô hình đã lưu\n"
            "6. So sánh GaussianHMM và GMMHMM\n"
            "0. Thoát"
        )
        choice = input("Chọn chức năng: ").strip()
        try:
            if choice == "1":
                train_and_evaluate("gaussian_hmm")
            elif choice == "2":
                train_and_evaluate("gmm_hmm")
            elif choice == "3":
                file_path = input("Đường dẫn file WAV: ").strip().strip('"')
                _show_prediction(file_path, _choose_model())
            elif choice == "4":
                kind = _choose_model()
                prediction, scores = predict_microphone(kind=kind)
                print(f"Dự đoán: {prediction}")
                print("Log-likelihood:", ", ".join(
                    f"{label}={score:.3f}" for label, score in scores.items()
                ))
            elif choice == "5":
                kind = _choose_model()
                result = evaluate_existing([kind])[kind]
                print(result["classification_report"])
            elif choice == "6":
                results = evaluate_existing(list(MODEL_KINDS))
                comparison_path = write_comparison(results)
                print(f"Đã ghi bảng so sánh: {comparison_path}")
                for kind, metrics in results.items():
                    print(
                        f"{kind}: accuracy={metrics['accuracy']:.4f}, "
                        f"macro-F1={metrics['f1_macro']:.4f}, "
                        f"predict={metrics['prediction_seconds']:.3f}s"
                    )
            elif choice == "0":
                return
            else:
                print("Lựa chọn không hợp lệ.")
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"Lỗi: {exc}")


if __name__ == "__main__":
    run_menu()
