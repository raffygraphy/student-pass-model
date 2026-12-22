import pandas as pd
import pytest

from student_model.config import config
from student_model.evaluate import evaluate
from student_model.pipeline import MODEL_NAMES, build_pipeline
from student_model.predict import generate_predictions
from student_model.processing.data_handling import load_dataset, separate_data
from student_model.processing.preprocessing import (
    CustomLabelEncoder,
    MeanImputer,
    ModeImputer,
    OrderedEncoder,
)


# A fixture is reusable test data: any test that names it as an argument gets it.
@pytest.fixture
def one_student():
    return {
        "study_hours": 8.0,
        "sleep_hours": 7.0,
        "attendance_pct": 92.0,
        "previous_score": 75,
        "assignments_pct": 88,
        "screen_time_hours": 3.5,
        "extracurricular": "Yes",
        "part_time_job": "No",
        "internet_access": "Yes",
        "parent_education": "College",
    }


# --- Predictions -----------------------------------------------------------

def test_one_student_gets_one_prediction(one_student):
    result = generate_predictions(one_student)
    assert len(result["prediction"]) == 1


def test_prediction_is_0_or_1(one_student):
    result = generate_predictions(one_student)
    assert result["prediction"][0] in [0, 1]


def test_whole_test_file_is_predicted():
    test_data = load_dataset(config.TEST_FILE)
    result = generate_predictions(test_data)
    assert len(result["prediction"]) == len(test_data)  # one answer per student
    assert set(result["prediction"]) <= {0, 1}  # nothing but 0s and 1s


def test_blank_value_still_predicts(one_student):
    one_student["sleep_hours"] = None  # the imputer should fill this
    result = generate_predictions(one_student)
    assert result["prediction"][0] in [0, 1]


def test_missing_column_raises_keyerror(one_student):
    # What you saw in the REPL: leaving a key out entirely is an error, not a blank
    del one_student["study_hours"]
    with pytest.raises(KeyError):
        generate_predictions(one_student)


def test_model_beats_always_guessing_the_common_answer():
    results, _ = evaluate()
    assert results["accuracy"] > results["baseline_accuracy"]


def test_model_does_not_use_gender_or_the_answer():
    assert config.FAIRNESS_COLUMN not in config.FEATURES
    assert config.TARGET not in config.FEATURES


# --- The three model choices ------------------------------------------------

# parametrize runs the same test once per model name
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_every_model_can_train_and_predict(model_name):
    X, y = separate_data(load_dataset(config.TRAIN_FILE).head(200))
    X = X[config.FEATURES]
    predictions = build_pipeline(model_name).fit(X, y).predict(X)
    assert set(predictions) <= {0, 1}


# --- Preprocessing steps ---------------------------------------------------

def test_mean_imputer_fills_with_train_mean():
    train = pd.DataFrame({"study_hours": [2.0, 4.0, 6.0]})  # mean = 4.0
    new = pd.DataFrame({"study_hours": [None, 10.0]})

    imputer = MeanImputer(variables=["study_hours"]).fit(train)
    out = imputer.transform(new)

    assert out["study_hours"].tolist() == [4.0, 10.0]  # blank -> TRAIN mean, not new data's


def test_mode_imputer_fills_with_most_common():
    train = pd.DataFrame({"gender": ["F", "F", "M"]})
    out = ModeImputer(variables=["gender"]).fit(train).transform(
        pd.DataFrame({"gender": [None]})
    )
    assert out["gender"].tolist() == ["F"]


def test_label_encoder_maps_text_to_numbers():
    data = pd.DataFrame({"extracurricular": ["Yes", "No", "Yes"]})
    out = CustomLabelEncoder(variables=["extracurricular"]).fit(data).transform(data)
    assert out["extracurricular"].tolist() == [1, 0, 1]  # sorted: No=0, Yes=1


def test_ordered_encoder_keeps_the_order():
    data = pd.DataFrame({"parent_education": ["Postgraduate", "High School", "College"]})
    out = OrderedEncoder(orders=config.ORDERED_FEATURES).fit(data).transform(data)
    assert out["parent_education"].tolist() == [2, 0, 1]  # not alphabetical
