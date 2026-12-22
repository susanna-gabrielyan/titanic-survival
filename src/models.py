"""The baseline, the family rule and the three models we compare."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, FAMILY, NUMERIC

RANDOM_SEED = 42


class WomenSurvive(ClassifierMixin, BaseEstimator):
    """Baseline without any learning: all women survive, all men do not."""

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return (X["Sex"] == "female").astype(int).to_numpy()


class FamilyRule(WomenSurvive):
    """The baseline, corrected by what happened to the rest of the family.

    Women and boys who travelled together mostly lived or died together. If all
    of a passenger's known women and boys died, predict death; if all of them
    survived, predict survival. Everyone else gets the baseline answer.
    "Known" means in the data passed to fit, so validation answers are never used.
    """

    @staticmethod
    def _women_and_boys(X):
        return (X["Sex"] == "female") | (X["Title"] == "Master")

    def fit(self, X, y):
        super().fit(X, y)
        known = self._women_and_boys(X)
        survived = pd.Series(np.asarray(y), index=X.index)
        self.family_survival_ = survived[known].groupby(X.loc[known, FAMILY]).mean()
        return self

    def predict(self, X):
        prediction = super().predict(X).copy()
        applies = self._women_and_boys(X).to_numpy()
        survival = X[FAMILY].map(self.family_survival_).to_numpy()
        prediction[applies & (survival == 0)] = 0
        prediction[applies & (survival == 1)] = 1
        return prediction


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
        "family_rule": FamilyRule(),
        "logistic_regression": with_preprocessing(LogisticRegression(max_iter=1000)),
        "random_forest": with_preprocessing(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=RANDOM_SEED)),
        "gradient_boosting": with_preprocessing(GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.05, random_state=RANDOM_SEED)),
    }
