"""
Model factories for the analysis pipeline (final_evaluation.py, tune_models.py,
ensembles.py).

baseline_home, logreg, random_forest, xgboost and lightgbm are zero-argument
factories with fixed default settings and no class weights. tuned_model()
builds the same four models (not the baseline) with the hyperparameters it
is given. Every call returns a FRESH, unfitted estimator -- fresh matters
because tuning and stacking fit once PER FOLD; reusing an already-fitted
instance across folds would leak the previous fold's training data into the
next fold's model.
"""

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier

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
    """Fresh HomeWinRateBaseline."""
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
    silently.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE)),
    ])


# Default-parameter tree models (src/analysis/final_evaluation.py). Trees
# need no scaling, so no pipeline. Only n_estimators (random forest) and
# verbose (LightGBM) differ from the library defaults. Tuned versions come
# from tuned_model() below.

def random_forest() -> RandomForestClassifier:
    """Random forest with 500 trees; every other setting is the library default."""
    return RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE)


def xgboost() -> XGBClassifier:
    """XGBoost with library defaults."""
    return XGBClassifier(random_state=RANDOM_STATE)


def lightgbm() -> LGBMClassifier:
    """LightGBM with library defaults (log output off)."""
    return LGBMClassifier(random_state=RANDOM_STATE, verbose=-1)


# Tuned models (src/analysis/tune_models.py). One builder for every tuned
# model, so the tuning search, the final refit and later Stacking/Voting
# (via results/tables/best_params.json) all build the model the same way.

def tuned_model(model_name: str, params: dict, n_jobs: int = 1):
    """Fresh, unfitted model `model_name` with hyperparameters `params`."""
    params = dict(params)
    if model_name == "random_forest":
        return RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=n_jobs)
    if model_name == "xgboost":
        return XGBClassifier(**params, random_state=RANDOM_STATE, n_jobs=n_jobs)
    if model_name == "lightgbm":
        # num_leaves follows max_depth: the most leaves a tree that deep can have.
        params["num_leaves"] = 2 ** params["max_depth"] - 1
        return LGBMClassifier(**params, random_state=RANDOM_STATE, n_jobs=n_jobs, verbose=-1)
    if model_name == "logreg":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(**params, max_iter=2000, random_state=RANDOM_STATE)),
        ])
    raise ValueError(f"unknown model {model_name!r}")
