"""Everything that talks to MLflow, used by training_pipeline.py and compare_models.py.

mlflow is only imported when one of these scripts tracks a run, so predict.py,
evaluate.py and the tests work without it.
"""
import os
from pathlib import Path

import mlflow

from student_model.config import config

PROJECT_ROOT = Path(config.PACKAGE_ROOT).parent  # student-pass-model/
EXPERIMENT_NAME = "student-pass-v2"

# Classes MLflow should trust when saving. If you add a new preprocessing step, list it.
TRUSTED_CLASSES = [
    "student_model.processing.preprocessing.MeanImputer",
    "student_model.processing.preprocessing.ModeImputer",
    "student_model.processing.preprocessing.CustomLabelEncoder",
    "student_model.processing.preprocessing.OrderedEncoder",
    # sklearn's own tree storage, used by the tree and forest models. MLflow asks about
    # it because a tree file from a stranger could be harmful. We trained ours ourselves.
    "sklearn.tree._tree.Tree",
]


def setup_mlflow():
    """Say where runs are stored and which experiment they belong to."""
    # "mlflow run" already chose the database and experiment and opened a run for us.
    # It leaves that run's id here, so there is nothing to set up.
    if "MLFLOW_RUN_ID" in os.environ:
        return

    # Always work from student-pass-model/, so mlflow.db and mlruns/ land there
    # no matter where you launched the script from.
    os.chdir(PROJECT_ROOT)

    # Tracking URI = the database that holds params, metrics and run info
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # Experiment = a named group of runs (created the first time)
    mlflow.set_experiment(EXPERIMENT_NAME)


def log_pipeline(pipeline, X):
    """Save the whole trained pipeline in the current run, so you can load it later."""
    mlflow.sklearn.log_model(
        pipeline,
        name="model",
        input_example=X.head(3),  # records which columns go in
        # The pipeline uses our own classes, so ship their code with the model...
        code_paths=[str(PROJECT_ROOT / "student_model")],
        # ...and tell MLflow they are safe (it refuses classes it doesn't know)
        skops_trusted_types=TRUSTED_CLASSES,
    )


def log_training_run(run_name, params, metrics, pipeline, X):
    """Record one training as one MLflow run."""
    setup_mlflow()

    # start_run() opens one run; it closes itself when the "with" block ends.
    # Under "mlflow run" it continues the run that was already opened.
    with mlflow.start_run():
        mlflow.set_tag("mlflow.runName", run_name)
        mlflow.log_params(params)    # the settings you chose BEFORE training
        mlflow.log_metrics(metrics)  # the scores you got AFTER training
        # ARTIFACT = a file kept with the run. Here, the data it was trained on.
        mlflow.log_artifact(
            os.path.join(config.DATAPATH, config.TRAIN_FILE), artifact_path="data"
        )
        log_pipeline(pipeline, X)
