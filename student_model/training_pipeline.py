"""Train the model, save it, and record the run in MLflow.

Run from student-pass-model/:

    python student_model/training_pipeline.py
    python student_model/training_pipeline.py --c 0.1
    python student_model/training_pipeline.py --model forest
    python student_model/training_pipeline.py --no-mlflow     # train only, no tracking
"""
import argparse
import os
import sys
from pathlib import Path

# Make "import student_model" work when you run this file directly:
# add the folder ABOVE student_model/ (student-pass-model/) to Python's search path.
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from student_model.config import config  # noqa: E402
from student_model.pipeline import MODEL_NAMES, build_pipeline  # noqa: E402
from student_model.processing.data_handling import (  # noqa: E402
    load_dataset,
    save_pipeline,
    separate_data,
    split_data,
)


def load_inputs_and_answers(file_name):
    X, y = separate_data(load_dataset(file_name))
    return X[config.FEATURES], y


def score(pipeline, X, y, prefix):
    predictions = pipeline.predict(X)
    return {
        f"{prefix}_accuracy": accuracy_score(y, predictions),
        f"{prefix}_f1": f1_score(y, predictions, zero_division=0),
    }


def perform_training(model_name="logistic", c=1.0, test_size=0.2, use_mlflow=True):
    # Load the tracking code first, so a missing mlflow stops us before any training
    if use_mlflow:
        try:
            from student_model.tracking import log_training_run
        except ModuleNotFoundError as error:
            if error.name != "mlflow":
                raise
            sys.exit("MLflow is not installed in this environment. Use the conda.yaml "
                     "environment, or add --no-mlflow to train without tracking.")

    # 1. Load train.csv and hold back part of it for validation
    X, y = load_inputs_and_answers(config.TRAIN_FILE)
    X_train, X_val, y_train, y_val = split_data(X, y, test_size=test_size)

    # 2. Train on the rest and score both parts.
    #    val_* is the score for CHOOSING between runs.
    pipeline = build_pipeline(model_name, c)
    pipeline.fit(X_train, y_train)
    metrics = {
        # What always guessing the most common answer would score
        "baseline_accuracy": y_val.value_counts(normalize=True).max(),
        **score(pipeline, X_train, y_train, "train"),
        **score(pipeline, X_val, y_val, "val"),
    }

    # 3. Final model: retrain on ALL the training data, then save the .pkl
    pipeline.fit(X, y)
    save_pipeline(pipeline)

    # 4. Final exam: test.csv, students no training step has seen.
    #    test_* is only for REPORTING, never for choosing.
    X_test, y_test = load_inputs_and_answers(config.TEST_FILE)
    metrics.update(score(pipeline, X_test, y_test, "test"))

    # 5. Record everything as one MLflow run
    if use_mlflow:
        params = {"model": model_name, "test_size": test_size,
                  "features": ", ".join(config.FEATURES), "train_rows": len(X)}
        run_name = model_name
        if model_name == "logistic":  # trees have no C setting
            params["C"] = c
            run_name = f"logistic C={c}"
        log_training_run(run_name, params, metrics, pipeline, X)

    print(f"Validation accuracy: {metrics['val_accuracy']:.3f}")
    print(f"Test accuracy:       {metrics['test_accuracy']:.3f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, default="logistic")
    parser.add_argument("--c", type=float, default=1.0,
                        help="logistic only: smaller = simpler model, "
                             "larger = fits the data harder")
    parser.add_argument("--test-size", type=float, default=0.2,
                        help="share of train.csv held back for validation")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="train and save without recording a run")
    args = parser.parse_args()

    perform_training(args.model, args.c, args.test_size, use_mlflow=not args.no_mlflow)
