"""The baseline and the three models we compare."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, NUMERIC

RANDOM_SEED = 42


class WomenSurvive(ClassifierMixin, BaseEstimator):
    """Baseline without any learning: all women survive, all men do not."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return (X["Sex"] == "female").astype(int).to_numpy()


def with_preprocessing(model):
    """Fill gaps, scale and encode inside the pipeline.

    Medians are then learned from the training folds only, so nothing leaks
    from the validation fold into the model.
    """
    prepare = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(prepare, model)


def get_models() -> dict:
    return {
        "baseline": WomenSurvive(),
        "logistic_regression": with_preprocessing(LogisticRegression(max_iter=1000)),
        "random_forest": with_preprocessing(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=RANDOM_SEED)),
        "gradient_boosting": with_preprocessing(GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, random_state=RANDOM_SEED)),
    }
