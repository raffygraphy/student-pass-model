from sklearn.base import BaseEstimator, TransformerMixin

# Each class is an sklearn "transformer":
#   fit(X, y)    -> learns something from the TRAINING data (a mean, a mode, a mapping)
#   transform(X) -> applies what it learned to any data (train, test, new students)
# TransformerMixin gives us fit_transform() for free.
# BaseEstimator gives us get_params()/set_params() so the Pipeline can inspect and clone it.


# Fill blanks in numeric columns with the column mean
class MeanImputer(BaseEstimator, TransformerMixin):
    def __init__(self, variables=None):
        self.variables = variables

    def fit(self, X, y=None):
        # Remember each column's mean from the training data
        self.mean_dict = {}
        for col in self.variables:
            self.mean_dict[col] = X[col].mean()
        return self

    def transform(self, X):
        X = X.copy()  # never change the caller's DataFrame
        for col in self.variables:
            X[col] = X[col].fillna(self.mean_dict[col])
        return X


# Fill blanks in categorical columns with the most common value
class ModeImputer(BaseEstimator, TransformerMixin):
    def __init__(self, variables=None):
        self.variables = variables

    def fit(self, X, y=None):
        self.mode_dict = {}
        for col in self.variables:
            self.mode_dict[col] = X[col].mode()[0]
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.variables:
            X[col] = X[col].fillna(self.mode_dict[col])
        return X


# Turn text categories into numbers, in alphabetical order (No/Yes -> 0/1)
class CustomLabelEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, variables=None):
        self.variables = variables

    def fit(self, X, y=None):
        # Learn a mapping per column, e.g. {"No": 0, "Yes": 1}
        self.label_dict = {}
        for col in self.variables:
            categories = sorted(X[col].dropna().unique())
            self.label_dict[col] = {cat: i for i, cat in enumerate(categories)}
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.variables:
            X[col] = X[col].map(self.label_dict[col])
        return X


# Turn ORDERED categories into numbers that keep the order
# (High School=0, College=1, Postgraduate=2). CustomLabelEncoder sorts by alphabet,
# which would put College below High School, so we pass in the right order ourselves.
class OrderedEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, orders=None):
        self.orders = orders  # {"column": ["lowest", ..., "highest"]}

    def fit(self, X, y=None):
        self.order_dict = {}
        for col, categories in self.orders.items():
            self.order_dict[col] = {cat: i for i, cat in enumerate(categories)}
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.orders:
            X[col] = X[col].map(self.order_dict[col])
        return X


# How these get used in pipeline.py (lesson 58):
#   from student_model.config import config
#   MeanImputer(variables=config.NUM_FEATURES)
#   ModeImputer(variables=config.CAT_FEATURES)
#   CustomLabelEncoder(variables=config.YES_NO_FEATURES)
#   OrderedEncoder(orders=config.ORDERED_FEATURES)
