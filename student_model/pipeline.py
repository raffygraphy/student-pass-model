from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier

import student_model.processing.preprocessing as pp
from student_model.config import config

# The models you can choose from
MODEL_NAMES = ["logistic", "tree", "forest"]


def make_model(model_name, c=1.0):
    """Create one untrained model. Only logistic uses c."""
    if model_name == "logistic":
        return LogisticRegression(C=c, random_state=0)
    if model_name == "tree":
        return DecisionTreeClassifier(max_depth=5, random_state=0)
    if model_name == "forest":
        return RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, random_state=0
        )
    raise ValueError(f"Unknown model {model_name!r}, choose one of {MODEL_NAMES}")


def build_pipeline(model_name="logistic", c=1.0):
    """One object that does: clean -> encode -> scale -> predict.

    Each step is ("name", transformer). Data flows top to bottom.
    fit() runs fit+transform on every step, then fits the model at the end.
    predict() runs only transform on every step, then the model's predict.
    """
    return Pipeline(
        [
            # 1. Fill blank numbers with the training mean
            ("MeanImputation", pp.MeanImputer(variables=config.NUM_FEATURES)),
            # 2. Fill blank categories with the training mode
            ("ModeImputation", pp.ModeImputer(variables=config.CAT_FEATURES)),
            # 3. Turn Yes/No into 0/1 (after imputing, so no blanks are left)
            ("LabelEncoder", pp.CustomLabelEncoder(variables=config.YES_NO_FEATURES)),
            # 4. Turn ordered categories into 0, 1, 2
            ("OrderedEncoder", pp.OrderedEncoder(orders=config.ORDERED_FEATURES)),
            # 5. Squash every column into 0..1 so no feature dominates by size
            ("MinMaxScale", MinMaxScaler()),
            # 6. The model: predicts passed = 1 or 0
            ("Model", make_model(model_name, c)),
        ]
    )
