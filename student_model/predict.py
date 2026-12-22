import os
import sys
from pathlib import Path

# Same trick as training_pipeline.py so "import student_model" works
PACKAGE_ROOT = Path(os.path.abspath(os.path.dirname(__file__))).parent
sys.path.append(str(PACKAGE_ROOT))

import pandas as pd  # noqa: E402

from student_model.config import config  # noqa: E402
from student_model.processing.data_handling import load_dataset, load_pipeline  # noqa: E402

# Load the trained pipeline ONCE, when this module is imported
classification_pipeline = load_pipeline()


def generate_predictions(data_input):
    """Predict pass (1) / fail (0) for one or more students.

    data_input: a dict (one student) or a DataFrame (many students).
    """
    data = pd.DataFrame(data_input, index=[0]) if isinstance(data_input, dict) else data_input
    pred = classification_pipeline.predict(data[config.FEATURES])
    return {"prediction": pred.tolist()}


if __name__ == "__main__":
    # 1. Predict the unseen students in test.csv
    test_data = load_dataset(config.TEST_FILE)
    result = generate_predictions(test_data)
    print(f"Predicted {len(result['prediction'])} students, "
          f"{sum(result['prediction'])} pass")
    print("First 10:", result["prediction"][:10])

    # 2. Predict one made-up student (blank sleep_hours on purpose)
    student = {
        "study_hours": 8.0,
        "sleep_hours": None,
        "attendance_pct": 92.0,
        "previous_score": 75,
        "assignments_pct": 88,
        "screen_time_hours": 3.5,
        "extracurricular": "Yes",
        "part_time_job": "No",
        "internet_access": "Yes",
        "parent_education": "College",
    }
    print("One student:", generate_predictions(student))
