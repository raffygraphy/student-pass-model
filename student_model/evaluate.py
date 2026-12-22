import os
import sys
from pathlib import Path

# Same trick as training_pipeline.py so "import student_model" works
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from student_model.config import config  # noqa: E402
from student_model.predict import generate_predictions  # noqa: E402
from student_model.processing.data_handling import load_dataset, separate_data  # noqa: E402


def evaluate():
    """Score the SAVED model on test.csv, which training never sees."""
    test_data = load_dataset(config.TEST_FILE)
    X, y = separate_data(test_data)
    predictions = generate_predictions(X)["prediction"]

    results = {
        # The score you get by giving everyone the most common answer.
        # A model is only useful if it beats this.
        "baseline_accuracy": y.value_counts(normalize=True).max(),
        "accuracy": accuracy_score(y, predictions),
        "f1": f1_score(y, predictions),
    }

    # Fairness check: is the model about as accurate for each group?
    # (Students with a blank here are skipped.)
    correct = y == predictions
    by_group = correct.groupby(X[config.FAIRNESS_COLUMN]).mean()
    return results, by_group


if __name__ == "__main__":
    results, by_group = evaluate()
    for name, value in results.items():
        print(f"{name:<18} {value:.3f}")
    print(f"\nAccuracy by {config.FAIRNESS_COLUMN}:")
    for group, value in by_group.items():
        print(f"  {group}: {value:.3f}")
