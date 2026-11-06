"""
Voting and Stacking on the final split.

Base models: ENSEMBLE_BASE_MODELS (src/constants.py), each built with
train_models.tuned_model and its tuned settings for the SAME feature set
from results/tables/best_params.json. No new tuning.

Voting: fit the 4 base models on the 656 training rows, predict the 175
test matches, average the 4 P(home win) with equal weights.

Stacking:
  1. Out-of-sample base probabilities on the training seasons, with the
     expanding-window folds (EXPANDING_WINDOW_FOLDS): validation season
     2022-23 from models trained on 2021-22, 2023-24 from 2021-22 +
     2022-23, 2024-25 from 2021-22 to 2023-24. 2021-22 has no earlier
     season, so it gets no out-of-sample probability.
  2. Meta model: StandardScaler -> LogisticRegression(C=STACKING_META_C)
     on those 4 probabilities, trained on the validation-season rows.
  3. The 4 base models refit on all 656 training rows (the same fits as
     Voting) predict the test matches; the meta model turns their 4
     probabilities into one. The test season is used once, here.

Metrics and bootstrap intervals: compute_metrics and bootstrap_intervals
from final_evaluation.py (same seed, same 1000 resamples).

Writes results/tables/ensemble_results.csv (tracked) and
results/predictions/ensemble_predictions.csv (gitignored) only.

Run (ensembles + tests) with:

    python3 -m src.analysis.ensembles
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.feature_sets import load_features
from src.analysis.final_evaluation import (
    METRIC_NAMES, bootstrap_intervals, compute_metrics, final_split_masks,
)
from src.analysis.train_models import tuned_model
from src.constants import (
    ENSEMBLE_BASE_MODELS, EXPANDING_WINDOW_FOLDS, N_TEST_MATCHES, N_TRAIN_MATCHES,
    RANDOM_STATE, STACKING_META_C,
)

BEST_PARAMS_PATH = "results/tables/best_params.json"
RESULTS_TABLE_PATH = "results/tables/ensemble_results.csv"
PREDICTIONS_PATH = "results/predictions/ensemble_predictions.csv"

PARAMS_LABEL = "tuned"
FEATURE_SET_NAMES = ["A", "B", "C"]
N_JOBS = -1


def load_best_params() -> dict:
    """Tuned settings from best_params.json: {model: {set: params}}."""
    with open(BEST_PARAMS_PATH) as f:
        return json.load(f)


def meta_model() -> Pipeline:
    """Fresh, unfitted stacking meta model: StandardScaler -> LogisticRegression(C=STACKING_META_C)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logreg", LogisticRegression(C=STACKING_META_C, max_iter=2000, random_state=RANDOM_STATE)),
    ])


def base_probabilities(params: dict, X, y, meta, train_mask, predict_mask, fitted_ids: list) -> pd.DataFrame:
    """
    Fits the 4 base models on train_mask, returns their P(home win) on
    predict_mask (one column per base model). Every set of rows a model
    is FITTED on is appended to fitted_ids, for the tests.
    """
    probs = {}
    for name in ENSEMBLE_BASE_MODELS:
        model = tuned_model(name, params[name], n_jobs=N_JOBS)
        model.fit(X[train_mask], y[train_mask])
        fitted_ids.append(set(meta.loc[train_mask, "match_id"]))
        probs[name] = model.predict_proba(X[predict_mask])[:, 1]
    return pd.DataFrame(probs, index=X.index[predict_mask])


def run_set(set_name: str, best_params: dict) -> dict:
    """Voting and Stacking on one feature set. Returns everything the report and tests need."""
    params = {name: best_params[name][set_name] for name in ENSEMBLE_BASE_MODELS}
    X, y, meta = load_features(set_name)
    train_mask, test_mask = final_split_masks(meta)
    fitted_ids = []

    # Stacking step 1: out-of-sample probabilities on the validation seasons.
    oof = []
    for fold in EXPANDING_WINDOW_FOLDS:
        fold_train = meta["season"].isin(fold["train_seasons"])
        fold_val = meta["season"] == fold["validation_season"]
        oof.append(base_probabilities(params, X, y, meta, fold_train, fold_val, fitted_ids))
    oof = pd.concat(oof)
    y_oof = y.loc[oof.index]

    # Stacking step 2: meta model on those rows only.
    meta_lr = meta_model()
    meta_lr.fit(oof, y_oof)
    meta_rows = meta.loc[oof.index]

    # Final: base models on all 656 training rows, one prediction of the test season.
    n_fits_before_test = len(fitted_ids)
    test_base = base_probabilities(params, X, y, meta, train_mask, test_mask, fitted_ids)
    p_voting = test_base.mean(axis=1).to_numpy()
    p_stacking = meta_lr.predict_proba(test_base)[:, 1]

    y_test = y[test_mask].to_numpy()
    rows, preds = [], []
    for model_name, p in [("voting", p_voting), ("stacking", p_stacking)]:
        metrics = compute_metrics(y_test, p)
        intervals, n_skipped = bootstrap_intervals(y_test, p)
        row = {"model": model_name, "set": set_name, "params": PARAMS_LABEL,
               "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum())}
        for name in METRIC_NAMES:
            row[name] = metrics[name]
            row[f"{name}_ci_low"], row[f"{name}_ci_high"] = intervals[name]
        row["n_bootstrap_skipped"] = n_skipped
        rows.append(row)
        preds.append(pd.DataFrame({
            "match_id": meta.loc[test_mask, "match_id"].values,
            "season": meta.loc[test_mask, "season"].values,
            "model": model_name, "set": set_name, "params": PARAMS_LABEL,
            "y_true": y_test, "p_home_win": p,
        }))

    return {
        "rows": rows, "preds": preds, "test_base": test_base, "p_voting": p_voting,
        "meta_rows": meta_rows,
        "meta_coefficients": dict(zip(ENSEMBLE_BASE_MODELS, meta_lr.named_steps["logreg"].coef_[0])),
        "meta_intercept": float(meta_lr.named_steps["logreg"].intercept_[0]),
        "fitted_ids": fitted_ids, "n_fits_before_test": n_fits_before_test,
        "train_ids": set(meta.loc[train_mask, "match_id"]),
        "test_ids": list(meta.loc[test_mask, "match_id"]),
    }


def run_all() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Voting and Stacking on sets A, B and C. Returns (results, predictions, per_set details)."""
    best_params = load_best_params()
    per_set = {}
    for set_name in FEATURE_SET_NAMES:
        print(f"  set {set_name} ...", flush=True)
        per_set[set_name] = run_set(set_name, best_params)
    results = pd.DataFrame([r for s in per_set.values() for r in s["rows"]])
    predictions = pd.concat([p for s in per_set.values() for p in s["preds"]], ignore_index=True)
    return results, predictions, per_set


# ---------------------------------------------------------------------------
# Tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_outputs(per_set: dict, predictions: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TESTS")
    print("=" * 90)
    validation_seasons = {f["validation_season"] for f in EXPANDING_WINDOW_FOLDS}

    for set_name, s in per_set.items():
        # (1) Voting = mean of the 4 base probabilities.
        expected = s["test_base"][ENSEMBLE_BASE_MODELS].to_numpy().mean(axis=1)
        assert np.allclose(s["p_voting"], expected), f"FAIL: set {set_name} voting is not the mean."

        # (2) Meta model trained on exactly the validation-season rows.
        seasons = set(s["meta_rows"]["season"])
        n_meta = len(s["meta_rows"])
        _, _, meta = load_features(set_name)
        n_expected = int(meta["season"].isin(validation_seasons).sum())
        assert seasons == validation_seasons, f"FAIL: set {set_name} meta seasons {seasons}."
        assert n_meta == n_expected, f"FAIL: set {set_name} meta rows {n_meta}, expected {n_expected}."

        # (3) No test row in any fit; every fit before the final one stays
        # inside the training seasons, and the final base fits use exactly
        # the 656 training rows.
        test_ids = set(s["test_ids"])
        assert all(not (ids & test_ids) for ids in s["fitted_ids"]), f"FAIL: set {set_name} fitted on a test row."
        assert all(ids <= s["train_ids"] for ids in s["fitted_ids"])
        assert all(len(ids) == N_TRAIN_MATCHES for ids in s["fitted_ids"][s["n_fits_before_test"]:])
        print(f"  set {set_name}: voting = mean of 4 OK | meta rows {n_meta} from {sorted(seasons)} OK | "
              f"{len(s['fitted_ids'])} fits, 0 test rows OK")

    # (4) Same 175 test rows, same order, for every model and set.
    order = per_set["A"]["test_ids"]
    assert len(order) == N_TEST_MATCHES
    for (model, set_name), g in predictions.groupby(["model", "set"]):
        assert g["match_id"].tolist() == order, f"FAIL: {model}/{set_name} test rows differ."
    print(f"  same {N_TEST_MATCHES} test rows for every model and set: OK")
    print("  PASS")


if __name__ == "__main__":
    start = time.time()
    results, predictions, per_set = run_all()
    run_time = time.time() - start

    os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
    results.to_csv(RESULTS_TABLE_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    print("=" * 90)
    print("ENSEMBLES -- final split, test season scored once")
    print("=" * 90)
    print(results[["model", "set", *METRIC_NAMES]].round(4).to_string(index=False))

    print("\nStacking meta model coefficients (on standardised base probabilities):")
    coef = pd.DataFrame({k: {**s["meta_coefficients"], "intercept": s["meta_intercept"]}
                         for k, s in per_set.items()}).T
    coef.index.name = "set"
    print(coef.round(3).to_string())

    print(f"\nWrote {len(results)} rows to {RESULTS_TABLE_PATH}")
    print(f"Wrote {len(predictions)} rows to {PREDICTIONS_PATH}")

    test_outputs(per_set, predictions)
    print(f"\nRun time: {run_time:.0f} s")
