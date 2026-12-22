import os
import pathlib

import student_model

# Root of the installed package (the student_model/ folder)
PACKAGE_ROOT = pathlib.Path(student_model.__file__).resolve().parent

# Where the data lives
DATAPATH = os.path.join(PACKAGE_ROOT, "datasets")
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"

# Where the trained pipeline is saved
SAVE_MODEL_PATH = os.path.join(PACKAGE_ROOT, "trained_models")
MODEL_NAME = "student_pass_model.pkl"

# What we predict
TARGET = "passed"

# Numeric columns: missing values get filled with the mean
NUM_FEATURES = [
    "study_hours",
    "sleep_hours",
    "attendance_pct",
    "previous_score",
    "assignments_pct",
    "screen_time_hours",
]

# Yes/No columns: missing values get filled with the most common value, then become 0/1
YES_NO_FEATURES = ["extracurricular", "part_time_job", "internet_access"]

# Columns whose categories have a natural order, listed lowest to highest
ORDERED_FEATURES = {
    "parent_education": ["High School", "College", "Postgraduate"],
}

# Every text column (all of them get the most-common-value fill)
CAT_FEATURES = YES_NO_FEATURES + list(ORDERED_FEATURES)

# Inputs the model uses
FEATURES = NUM_FEATURES + CAT_FEATURES

# In the data but NOT given to the model. evaluate.py uses it to check that the
# predictions are equally good for both groups.
FAIRNESS_COLUMN = "gender"
