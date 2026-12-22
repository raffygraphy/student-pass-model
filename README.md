# student-pass-model

A practice ML package for the MLOps Bootcamp. It predicts whether a student **passes (1) or fails (0)** from study and lifestyle data, using an sklearn pipeline (fill blanks, encode categories, scale, logistic regression).

## Folder structure

```
student-pass-model/
├── README.md
├── MLproject                 # recipe for "mlflow run"
├── conda.yaml                # the environment, with fixed versions
├── requirements.txt          # the same versions, for a plain venv
├── setup.py                  # package metadata (Section 7)
├── .gitignore                # keeps environments and run history out of git
├── MANIFEST.in               # extra files to ship in the build
├── generate_data.py          # creates the synthetic dataset (fixed seed)
├── data_backup/              # the first, smaller dataset
├── tests/
│   └── test_prediction.py    # pytest tests (Section 6)
└── student_model/
    ├── __init__.py           # reads __version__ from VERSION
    ├── VERSION
    ├── config/config.py      # paths, target, feature lists
    ├── datasets/             # train.csv (2,400 rows), test.csv (600 rows)
    ├── processing/
    │   ├── data_handling.py  # load data, save/load the model
    │   └── preprocessing.py  # MeanImputer, ModeImputer, encoders
    ├── pipeline.py           # the sklearn Pipeline and the three model choices
    ├── training_pipeline.py  # train, save, and record the run in MLflow
    ├── compare_models.py     # tune three models with GridSearchCV
    ├── tracking.py           # the MLflow code the two scripts above share
    ├── predict.py            # load the model and predict
    ├── evaluate.py           # score the saved model on test.csv
    └── trained_models/       # student_pass_model.pkl ends up here
```

## Data

| Column | Type |
|---|---|
| `study_hours` (per week), `sleep_hours`, `screen_time_hours` (per day) | numeric |
| `attendance_pct`, `previous_score`, `assignments_pct` (0 to 100) | numeric |
| `extracurricular`, `part_time_job`, `internet_access` | Yes/No |
| `parent_education` (High School < College < Postgraduate) | ordered category |
| `gender` (F/M) | not used by the model, only for the fairness check |
| `passed` (1/0) | target |

The students are synthetic, created by `generate_data.py`. About 5% of values are blank, as in real records.

## Run it yourself with MLflow

You need [conda](https://conda-forge.org/download/) and git.

```bash
git clone https://github.com/raffygraphy/student-pass-model.git
cd student-pass-model
conda env create -f conda.yaml
conda activate student-pass-model
```

Run the tests, then train and compare three models:

```bash
mlflow run . -e test
mlflow run . -e compare --experiment-name student-pass-v2
```

Open the results at http://127.0.0.1:5001, in the `student-pass-v2` experiment:

```bash
mlflow ui --port 5001
```

The first `mlflow run` takes a few minutes, because it builds its own copy of the environment. The runs you see are your own: run history stays on each person's computer and is not part of this repository.

| Model | Cross-validation accuracy | Validation accuracy | Validation F1 |
|---|---|---|---|
| Logistic Regression | 0.844 | 0.823 | 0.876 |
| Random Forest | 0.838 | 0.833 | 0.884 |
| Decision Tree | 0.807 | 0.794 | 0.854 |
| Always guessing "pass" | | 0.706 | |

Logistic Regression was chosen for its cross-validation accuracy. On the 600 unseen students in `test.csv`, it then scored **0.813** accuracy.

Other commands to try:

```bash
mlflow run . --experiment-name student-pass-v2                   # train once
mlflow run . --experiment-name student-pass-v2 -P C=0.1          # change a setting
mlflow run . --experiment-name student-pass-v2 -P model=forest   # another model
```

### Which score counts?

One training run records all of its scores together:

| Metric | Scored on | Use it to |
|---|---|---|
| `train_*` | Students the model learned from | Spot overfitting, when it is much higher than `val_*` |
| `val_*` | A part of `train.csv` held back | **Choose** the best run |
| `test_*` | `test.csv`, never used in training | **Report** the final result |

Picking the run with the best `test_*` would turn the test students into part of the choice, and they would no longer be a fair check.

`mlflow run . -e test` is different: it runs the code tests with pytest.

### If something looks wrong

- **`ModuleNotFoundError` during `mlflow run`:** a `.venv` is active on top of conda. Run `deactivate`, then try again.
- **A run has no metrics:** it is probably from `mlflow run . -e test`, which only runs pytest and lands in the `Default` experiment. The training runs are in `student-pass-v2`.
- **The UI is empty:** start it from the project folder, where `mlflow.db` is.

## Setup without MLflow

In a fresh environment:

```bash
conda create -n studentpass python=3.10
conda activate studentpass
pip install -r requirements.txt
```

Or with a plain venv:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Train

```bash
python student_model/training_pipeline.py               # records the run in MLflow
python student_model/training_pipeline.py --no-mlflow   # trains only
```

Both save `student_model/trained_models/student_pass_model.pkl`. The file always holds the **last** model you trained, while MLflow keeps the model from every run. Without MLflow installed, use `--no-mlflow`.

## Evaluate

```bash
python student_model/evaluate.py
```

Scores the saved model on `test.csv`, compares it with always guessing the most common answer, and shows accuracy per gender.

## Predict

```bash
python student_model/predict.py
```

Predicts the 600 students in `test.csv` and one example student.

From Python:

```python
from student_model.predict import generate_predictions

generate_predictions({
    "study_hours": 8.0, "sleep_hours": 7.0, "attendance_pct": 92.0,
    "previous_score": 75, "assignments_pct": 88, "screen_time_hours": 3.5,
    "extracurricular": "Yes", "part_time_job": "No", "internet_access": "Yes",
    "parent_education": "College",
})
# {'prediction': [1]}
```
