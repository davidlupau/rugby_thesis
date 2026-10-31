"""
Final-split evaluation: fit every model on the 4 training seasons
(2021-22 to 2024-25, 656 matches) and score it on the held-out 2025-26
season (175 matches), with 95% bootstrap intervals on the test set.

This run uses DEFAULT parameters only (src/analysis/train_models.py) --
a first rough result, not the final one: no tuning yet. The tuning step
will use the expanding-window folds (src/constants.py
EXPANDING_WINDOW_FOLDS) on the training seasons only. Nothing here
looks at the test set to make a choice: the models, their settings and
the feature sets are fixed before the test rows are scored.

Metrics (compute_metrics): accuracy and Cohen's Kappa on the class
prediction (home win if P(home win) >= 0.5), ROC AUC and log loss on
P(home win) itself.

Bootstrap (bootstrap_intervals): 1000 resamples of the 175 test matches
with replacement, fixed seed, the 4 metrics on each, 2.5 and 97.5
percentiles. The same seed gives every model the SAME 1000 resamples. A
resample with only one class (AUC and Kappa undefined) is skipped and
counted.

Read-only on data/final/top14_features.csv (via load_features). Writes
results/tables/default_models_results.csv (tracked) and
results/predictions/default_models_predictions.csv (gitignored) only.

Run standalone (run + tests) with:

    python3 -m src.analysis.final_evaluation
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, log_loss, roc_auc_score

from src.analysis.feature_sets import load_features
from src.analysis.train_models import baseline_home, lightgbm, logreg, random_forest, xgboost
from src.constants import FINAL_SPLIT, N_TEST_HOME_WINS, N_TEST_MATCHES, RANDOM_STATE

RESULTS_TABLE_PATH = "results/tables/default_models_results.csv"
PREDICTIONS_PATH = "results/predictions/default_models_predictions.csv"

# Written in every output row, so these numbers are never mistaken for
# the tuned, final results.
PARAMS_LABEL = "default"

METRIC_NAMES = ["accuracy", "kappa", "roc_auc", "log_loss"]

N_BOOTSTRAP = 1000
CI_PERCENTILES = (2.5, 97.5)

THRESHOLD = 0.5

# The baseline ignores X, so it runs once (on set A's rows, which are the
# same 831 rows as B and C) and gets set "n/a".
MODELS = [random_forest, xgboost, lightgbm, logreg]
FEATURE_SET_NAMES = ["A", "B", "C"]


def compute_metrics(y_true, p_home_win) -> dict:
    """Accuracy/Kappa on the class at THRESHOLD; AUC/log loss on the probability."""
    y_true = np.asarray(y_true)
    p_home_win = np.asarray(p_home_win)
    y_pred = (p_home_win >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, p_home_win),
        "log_loss": log_loss(y_true, p_home_win, labels=[0, 1]),
    }


def bootstrap_intervals(y_true, p_home_win) -> tuple[dict, int]:
    """
    Returns ({metric: (low, high)}, n_skipped): the 2.5/97.5 percentiles
    of each metric over N_BOOTSTRAP resamples of the test rows, drawn
    with replacement. A resample with only one class is skipped (AUC
    and Kappa are undefined there) and counted in n_skipped.
    """
    y_true = np.asarray(y_true)
    p_home_win = np.asarray(p_home_win)
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)

    samples = {name: [] for name in METRIC_NAMES}
    n_skipped = 0
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            n_skipped += 1
            continue
        for name, value in compute_metrics(y_true[idx], p_home_win[idx]).items():
            samples[name].append(value)

    intervals = {name: tuple(np.percentile(values, CI_PERCENTILES)) for name, values in samples.items()}
    return intervals, n_skipped


def final_split_masks(meta: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Train/test row masks of FINAL_SPLIT -- chosen by season only, never at random."""
    train_mask = meta["season"].isin(FINAL_SPLIT["train_seasons"])
    test_mask = meta["season"] == FINAL_SPLIT["test_season"]
    return train_mask, test_mask


def run_final_split(model_factory, set_name: str) -> tuple[dict, pd.DataFrame]:
    """
    Fits one fresh model on the training seasons, predicts the test
    season. Returns (results_row, predictions): one results row with
    the 4 metrics and their intervals, and one prediction row per test
    match (match_id, season, model, set, params, y_true, p_home_win).
    """
    X, y, meta = load_features(set_name)
    train_mask, test_mask = final_split_masks(meta)

    model = model_factory()
    model.fit(X[train_mask], y[train_mask])
    p_home_win = model.predict_proba(X[test_mask])[:, 1]
    y_test = y[test_mask].to_numpy()

    metrics = compute_metrics(y_test, p_home_win)
    intervals, n_skipped = bootstrap_intervals(y_test, p_home_win)

    row = {
        "model": model_factory.__name__, "set": set_name, "params": PARAMS_LABEL,
        "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum()),
    }
    for name in METRIC_NAMES:
        row[name] = metrics[name]
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = intervals[name]
    row["n_bootstrap_skipped"] = n_skipped

    predictions = pd.DataFrame({
        "match_id": meta.loc[test_mask, "match_id"].values,
        "season": meta.loc[test_mask, "season"].values,
        "model": model_factory.__name__, "set": set_name, "params": PARAMS_LABEL,
        "y_true": y_test,
        "p_home_win": p_home_win,
    })
    return row, predictions


def run_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The baseline once, then every model on every feature set."""
    rows, preds = [], []

    row, pred = run_final_split(baseline_home, "A")
    row["set"], pred["set"] = "n/a", "n/a"
    rows.append(row)
    preds.append(pred)

    for model_factory in MODELS:
        for set_name in FEATURE_SET_NAMES:
            row, pred = run_final_split(model_factory, set_name)
            rows.append(row)
            preds.append(pred)

    return pd.DataFrame(rows), pd.concat(preds, ignore_index=True)


# ---------------------------------------------------------------------------
# Tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_outputs(results: pd.DataFrame, predictions: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TESTS")
    print("=" * 90)

    for set_name in FEATURE_SET_NAMES:
        X, _, meta = load_features(set_name)
        n_nan = int(X.isna().sum().sum())
        n_test = int(final_split_masks(meta)[1].sum())
        print(f"  set {set_name}: empty input values {n_nan}, test rows {n_test}")
        assert n_nan == 0, f"FAIL: set {set_name} has {n_nan} empty input values."
        assert n_test == N_TEST_MATCHES, f"FAIL: set {set_name} has {n_test} test rows, expected {N_TEST_MATCHES}."

    assert (results["n_test"] == N_TEST_MATCHES).all(), "FAIL: a model was not scored on 175 test rows."
    assert (predictions.groupby(["model", "set"]).size() == N_TEST_MATCHES).all(), \
        "FAIL: a model/set does not have exactly 175 predictions."
    p = predictions["p_home_win"]
    print(f"  probabilities: min {p.min():.4f}, max {p.max():.4f}, empty {int(p.isna().sum())}")
    assert p.notna().all() and p.between(0, 1).all(), "FAIL: a probability is empty or outside [0, 1]."

    base = results[results["model"] == "baseline_home"].iloc[0]
    expected_accuracy = N_TEST_HOME_WINS / N_TEST_MATCHES
    print(f"  baseline: accuracy {base['accuracy']:.4f} (expected {expected_accuracy:.4f}), "
          f"kappa {base['kappa']:.4f} (expected 0)")
    assert abs(base["accuracy"] - expected_accuracy) < 1e-9, "FAIL: baseline accuracy is not 127/175."
    assert base["kappa"] == 0, "FAIL: baseline kappa is not 0."
    print("  PASS: 175 test rows, probabilities in [0, 1], baseline as expected, no empty input.")


if __name__ == "__main__":
    results, predictions = run_all()

    os.makedirs(os.path.dirname(RESULTS_TABLE_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
    results.to_csv(RESULTS_TABLE_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("=" * 90)
    print(f"FINAL SPLIT -- {PARAMS_LABEL.upper()} PARAMETERS, NOT FINAL RESULTS")
    print("=" * 90)
    print(results[["model", "set", *METRIC_NAMES, "n_bootstrap_skipped"]].round(4).to_string(index=False))
    print(f"\nWrote {len(results)} rows to {RESULTS_TABLE_PATH}")
    print(f"Wrote {len(predictions)} rows to {PREDICTIONS_PATH}")

    test_outputs(results, predictions)
