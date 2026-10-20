"""
Model factories for the walking-skeleton pipeline (src/analysis/evaluate_models.py).

Each function here is a zero-argument factory returning a FRESH, unfitted
scikit-learn estimator -- fresh matters because evaluate_models.py calls
the factory once PER FOLD; reusing an already-fitted instance across folds
would leak the previous fold's training data into the next fold's model.

No tuning, no class weights -- fixed settings only, per the walking-
skeleton brief. The goal here is a working pipeline every later model
(including the eventual ensembles) can plug into the same way, not a
good model.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.constants import RANDOM_STATE


class HomeWinRateBaseline(BaseEstimator, ClassifierMixin):
    """
    Always predicts the home-win rate of its training data as P(home_win),
    for every row, regardless of X's content. Implements the same
    fit/predict/predict_proba interface as any scikit-learn classifier
    (classes_ = [0, 1], predict_proba shape (n_rows, 2)) so the evaluator
    can call it exactly like logreg, with no special case.
    """

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.rate_ = float(y.mean())
        return self

    def predict_proba(self, X):
        n_rows = len(X)
        p_home_win = np.full(n_rows, self.rate_)
        return np.column_stack([1 - p_home_win, p_home_win])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def baseline_home() -> HomeWinRateBaseline:
    return HomeWinRateBaseline()


def logreg() -> Pipeline:
    """
    StandardScaler -> LogisticRegression(C=1.0).
    The scaler lives inside the pipeline, so calling .fit(X_train, y_train)
    fits its mean/std on the training rows only; .predict_proba(X_test)
    reuses those training-only statistics, never recomputing anything from
    the test rows.

    No imputer: load_features() drops every match with an empty feature,
    so X never has one. If an empty value ever reaches this pipeline,
    StandardScaler passes it through and LogisticRegression raises a
    ValueError -- a data problem stops the run instead of being filled in
    silently (evaluate_models.py TEST (b)).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)),
    ])
