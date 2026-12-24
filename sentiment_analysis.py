from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from sentiment_core import (
    DEFAULT_MODEL_PATH,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    DEFAULT_VAL_CSV,
    build_submission_frame,
    ensure_model_bundle,
    evaluate_frame,
    load_project_split,
    metrics_dataframe,
    predict_text,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, evaluate, and run the Hinglish sentiment classifier."
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=DEFAULT_TRAIN_CSV,
        help="Training CSV path (headerless id,text,label).",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=DEFAULT_VAL_CSV,
        help="Validation CSV path (headerless id,text,label).",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=DEFAULT_TEST_CSV,
        help="Test CSV path (headerless id,text[,label]).",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Joblib path for the cached best model bundle.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("./submission.csv"),
        help="Where to save predictions for the test CSV.",
    )
    parser.add_argument(
        "--predict-text",
        type=str,
        default="",
        help="Optional custom text to classify after loading the model.",
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Ignore the cached bundle and train again.",
    )
    parser.add_argument(
        "--skip-test-output",
        action="store_true",
        help="Skip generating predictions for the test CSV.",
    )
    return parser.parse_args()


def _print_metrics_table(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        return

    printable = metrics.rename(
        columns={
            "model_name": "Model",
            "accuracy": "Accuracy",
            "macro_f1": "Macro F1",
        }
    )
    print(
        printable.to_string(
            index=False,
            formatters={
                "Accuracy": "{:.4f}".format,
                "Macro F1": "{:.4f}".format,
            },
        )
    )


def main() -> None:
    args = parse_args()
    bundle = ensure_model_bundle(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        model_path=args.model_path,
        force_retrain=args.force_retrain,
    )

    print(f"Selected model         : {bundle['model_name']}")
    print(f"Validation accuracy    : {bundle['accuracy']:.4f}")
    print(f"Validation macro-F1    : {bundle['macro_f1']:.4f}")
    print(f"Training rows          : {bundle['train_rows']:,}")
    print(f"Validation rows        : {bundle['val_rows']:,}")
    print(f"Model bundle           : {args.model_path.resolve()}")
    print()
    _print_metrics_table(metrics_dataframe(bundle))

    if args.predict_text.strip():
        prediction = predict_text(args.predict_text, bundle)
        print("\nCustom prediction")
        print(f"Input                 : {prediction['input_text']}")
        print(f"Detected script       : {prediction['detected_script']}")
        print(f"Sentiment             : {prediction['sentiment']}")
        print(f"Predicted label       : {prediction['predicted_label']}")
        print(f"Confidence            : {prediction['confidence']:.4f}")

    if args.skip_test_output:
        return

    test_frame = load_project_split(args.test_csv, expect_labels=False)
    submission = build_submission_frame(test_frame, bundle)
    submission.to_csv(args.output, index=False)

    print(f"\nSaved predictions      : {args.output.resolve()}")
    print("Prediction counts")
    print(submission["sentiment"].value_counts().to_string())

    if "label" in test_frame.columns and test_frame["label"].notna().all():
        test_accuracy, test_macro_f1 = evaluate_frame(test_frame, bundle)
        print(f"\nHeld-out test accuracy : {test_accuracy:.4f}")
        print(f"Held-out test macro-F1 : {test_macro_f1:.4f}")


if __name__ == "__main__":
    main()
