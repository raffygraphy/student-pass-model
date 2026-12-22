"""Find good settings for three models with GridSearchCV, and log one run for each.

    python student_model/compare_models.py      (or: mlflow run . -e compare)

This only compares. The saved .pkl is not changed.
"""
import os
import sys
from pathlib import Path

# Same trick as training_pipeline.py so "import student_model" works
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

import mlflow  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402

from student_model.config import config  # noqa: E402
from student_model.pipeline import build_pipeline  # noqa: E402
from student_model.processing.data_handling import split_data  # noqa: E402
from student_model.tracking import log_pipeline, setup_mlflow  # noqa: E402
from student_model.training_pipeline import (  # noqa: E402
    load_inputs_and_answers,
    score,
)

# The settings to try for each model. "Model__C" = the C setting of the "Model" step.
GRIDS = {
    "logistic": {"Model__C": [0.1, 1.0, 10.0]},
    "tree": {"Model__max_depth": [3, 5, 8], "Model__min_samples_leaf": [1, 10, 30]},
    "forest": {"Model__max_depth": [5, 10, None], "Model__min_samples_leaf": [1, 5, 15]},
}


def search_and_log(model_name, X_train, X_val, y_train, y_val):
    # Cross-validation splits the TRAINING part 5 ways and tests every setting on each
    # piece, so the settings are chosen without looking at the validation students.
    search = GridSearchCV(build_pipeline(model_name), GRIDS[model_name],
                          cv=5, scoring="accuracy", n_jobs=2)

    # nested=True files this run under the parent run opened in main()
    with mlflow.start_run(run_name=model_name, nested=True):
        search.fit(X_train, y_train)  # ends by retraining the best settings on X_train
        scores = {"cv_accuracy": search.best_score_, **score(search, X_val, y_val, "val")}

        mlflow.log_param("model", model_name)
        mlflow.log_params(search.best_params_)
        mlflow.log_metrics(scores)
        log_pipeline(search.best_estimator_, X_train)
    return scores, search.best_estimator_


def main():
    setup_mlflow()
    X, y = load_inputs_and_answers(config.TRAIN_FILE)
    X_train, X_val, y_train, y_val = split_data(X, y)
    baseline = y_val.value_counts(normalize=True).max()

    with mlflow.start_run():  # the parent run
        mlflow.set_tag("mlflow.runName", "compare models")
        mlflow.log_metric("baseline_accuracy", baseline)
        results, trained = {}, {}
        for name in GRIDS:
            results[name], trained[name] = search_and_log(
                name, X_train, X_val, y_train, y_val
            )

        # Choose on cv_accuracy: it averages 5 scores, so it depends less on luck
        best = max(results, key=lambda name: results[name]["cv_accuracy"])
        mlflow.log_param("best_model", best)

        # Only the winner takes the final exam on test.csv, and only once
        test_scores = score(trained[best], *load_inputs_and_answers(config.TEST_FILE), "test")
        mlflow.log_metrics(test_scores)

    print(f"\n{'model':<10} cv_accuracy  val_accuracy  val_f1")
    for name, s in results.items():
        print(f"{name:<10} {s['cv_accuracy']:<12.3f} {s['val_accuracy']:<13.3f} {s['val_f1']:.3f}")
    print(f"Always guessing the most common answer: {baseline:.3f}")
    print(f"Best model: {best}, accuracy on test.csv: {test_scores['test_accuracy']:.3f}")


if __name__ == "__main__":
    main()
