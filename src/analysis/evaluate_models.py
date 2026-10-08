"""
Walking skeleton: one end-to-end expanding-window evaluation run, producing
the first results table every later model (including the eventual
ensembles) will plug into the same way. The goal here is a working
pipeline, not a good model.

Folds (src/constants.py EXPANDING_WINDOW_FOLDS):
    fold 1: train 2021-22,            test 2022-23
    fold 2: train 2021-22 to 2022-23, test 2023-24
    fold 3: train 2021-22 to 2023-24, test 2024-25
2025-26 is not used yet (decision pending) -- simply not named in any fold.

load_features(set_name) (src/analysis/feature_sets.py) is called ONCE per
run_expanding_window call, not once per fold: its roll_ features are
already built strictly from each team's previous matches (see
build_rolling_features.py), so there is nothing to recompute inside a
fold -- only the train/test SLICE changes per fold, never the features
themselves.

Read-only on data/final/top14_features.csv (via load_features). Writes
results/tables/skeleton_results.csv and results/predictions/
skeleton_predictions.csv only. Does not modify top14_complete.csv,
top14_features.csv, build_rolling_features.py, or feature_sets.py.

Run standalone (orchestration + tests + report) with:

    python3 -m src.analysis.evaluate_models
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score,
)

from src.analysis.feature_sets import load_features
from src.analysis.train_models import baseline_home, logreg
from src.constants import EXPANDING_WINDOW_FOLDS, SEASONS

RESULTS_TABLE_PATH = "results/tables/skeleton_results.csv"
PREDICTIONS_PATH = "results/predictions/skeleton_predictions.csv"

METRIC_NAMES = ["accuracy", "balanced_accuracy", "roc_auc", "log_loss", "brier_score"]


def compute_metrics(y_true, p_home_win) -> dict:
    """Threshold 0.5 for accuracy/balanced_accuracy; the rest use the raw probability."""
    y_true = np.asarray(y_true)
    p_home_win = np.asarray(p_home_win)
    y_pred = (p_home_win >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, p_home_win),
        "log_loss": log_loss(y_true, p_home_win, labels=[0, 1]),
        "brier_score": brier_score_loss(y_true, p_home_win),
    }


def run_expanding_window(model_factory, set_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (results, predictions):
        results     -- one row per fold + one pooled row: model, set, fold,
                        test_season, and the 5 metrics.
        predictions  -- one row per test match across all 3 folds:
                        match_id, season, model, set, y_true, p_home_win.
    model_factory is called once PER FOLD so every fold trains a fresh,
    unfitted model.
    """
    model_name = model_factory.__name__
    X, y, meta = load_features(set_name)

    results_rows = []
    pred_rows = []
    pooled_y_true, pooled_p = [], []

    for fold_idx, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        train_mask = meta["season"].isin(fold["train_seasons"])
        test_mask = meta["season"] == fold["test_season"]

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        model = model_factory()
        model.fit(X_train, y_train)
        p_home_win = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, p_home_win)
        results_rows.append({
            "model": model_name, "set": set_name, "fold": fold_idx,
            "test_season": fold["test_season"], **metrics,
        })

        pred_rows.append(pd.DataFrame({
            "match_id": meta.loc[test_mask, "match_id"].values,
            "season": meta.loc[test_mask, "season"].values,
            "model": model_name, "set": set_name,
            "y_true": y_test.values,
            "p_home_win": p_home_win,
        }))

        pooled_y_true.append(y_test)
        pooled_p.append(p_home_win)

    pooled_y_true = pd.concat(pooled_y_true)
    pooled_p = np.concatenate(pooled_p)
    pooled_metrics = compute_metrics(pooled_y_true, pooled_p)
    pooled_test_seasons = ",".join(f["test_season"] for f in EXPANDING_WINDOW_FOLDS)
    results_rows.append({
        "model": model_name, "set": set_name, "fold": "pooled",
        "test_season": pooled_test_seasons, **pooled_metrics,
    })

    results = pd.DataFrame(results_rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    return results, predictions


# ---------------------------------------------------------------------------
# Tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_fold_ordering() -> None:
    print("\n" + "=" * 90)
    print("TEST (a) -- every fold's training seasons are strictly earlier than its test season")
    print("=" * 90)

    for i, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        test_idx = SEASONS.index(fold["test_season"])
        train_idxs = [SEASONS.index(s) for s in fold["train_seasons"]]
        ok = all(idx < test_idx for idx in train_idxs)
        print(f"  fold {i}: train {fold['train_seasons']} -> test {fold['test_season']}: "
              f"{'OK' if ok else 'FAIL'}")
        assert ok, f"FAIL: fold {i} has a training season not strictly earlier than its test season."
    print("  PASS: every fold respects chronological ordering.")


def test_imputer_median_matches_training(set_name: str = "C") -> None:
    print("\n" + "=" * 90)
    print(f"TEST (b) -- fitted imputer median equals the training-X-only median (set {set_name!r}, fold 1)")
    print("=" * 90)

    X, y, meta = load_features(set_name)
    fold = EXPANDING_WINDOW_FOLDS[0]
    train_mask = meta["season"].isin(fold["train_seasons"])
    X_train = X[train_mask]

    model = logreg()
    model.fit(X_train, y[train_mask])

    fitted_median = model.named_steps["imputer"].statistics_
    independent_median = X_train.median().values

    match = np.allclose(fitted_median, independent_median, equal_nan=True)
    print(f"  columns checked: {len(fitted_median)}")
    print(f"  max absolute difference: {np.nanmax(np.abs(fitted_median - independent_median))}")
    assert match, "FAIL: the fitted imputer's median does not match the training-X-only median."
    print("  PASS: the fitted imputer's median matches X_train's median exactly.")


def test_baseline_accuracy_equals_test_home_win_share() -> None:
    print("\n" + "=" * 90)
    print("TEST (c) -- baseline's pooled accuracy equals the pooled test seasons' home-win share")
    print("=" * 90)

    results, predictions = run_expanding_window(baseline_home, "A")
    pooled_row = results[results["fold"] == "pooled"].iloc[0]

    baseline_preds = predictions[(predictions["model"] == "baseline_home")]
    actual_share = baseline_preds["y_true"].mean()

    print(f"  training home-win rate per fold (always > 0.5 -> baseline always predicts 'home win'):")
    for fold in EXPANDING_WINDOW_FOLDS:
        # recomputed independently here, not reusing run_expanding_window's internals
        _, y, meta = load_features("A")
        train_rate = y[meta["season"].isin(fold["train_seasons"])].mean()
        print(f"    train {fold['train_seasons']}: {train_rate:.4f}")

    print(f"  baseline pooled accuracy: {pooled_row['accuracy']:.6f}")
    print(f"  pooled test-season home-win share: {actual_share:.6f}")
    assert abs(pooled_row["accuracy"] - actual_share) < 1e-9, (
        "FAIL: baseline's pooled accuracy does not equal the test seasons' home-win share."
    )
    print("  PASS: equal, as expected -- the baseline predicts 'home win' for every single test "
          "row (training rate is always above the 0.5 threshold), so its accuracy is exactly the "
          "actual home-win share.")


# ---------------------------------------------------------------------------
# Report -- printed only.
# ---------------------------------------------------------------------------

def report(all_results: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("REPORT")
    print("=" * 90)

    print("\n(a) results table")
    print(all_results.to_string(index=False))

    print("\n(b) training / test rows per fold (set-independent -- same folds for every model/set)")
    _, y, meta = load_features("A")
    for i, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        n_train = int(meta["season"].isin(fold["train_seasons"]).sum())
        n_test = int((meta["season"] == fold["test_season"]).sum())
        print(f"  fold {i}: train {fold['train_seasons']} ({n_train} rows), "
              f"test {fold['test_season']} ({n_test} rows)")

    print("\n(c) home-win share per test season")
    test_seasons = [f["test_season"] for f in EXPANDING_WINDOW_FOLDS]
    df_t = pd.DataFrame({"season": meta["season"], "target_home_win": y})
    per_season = df_t[df_t["season"].isin(test_seasons)].groupby("season")["target_home_win"].agg(
        ["mean", "sum", "count"]
    )
    print(per_season.to_string())


if __name__ == "__main__":
    all_results_parts = []
    all_predictions_parts = []

    combos = [(baseline_home, "A"), (logreg, "A"), (logreg, "B"), (logreg, "C")]
    for model_factory, set_name in combos:
        res, preds = run_expanding_window(model_factory, set_name)
        if model_factory is baseline_home:
            res["set"] = "n/a"
            preds["set"] = "n/a"
        all_results_parts.append(res)
        all_predictions_parts.append(preds)

    all_results = pd.concat(all_results_parts, ignore_index=True)
    all_predictions = pd.concat(all_predictions_parts, ignore_index=True)

    print("=" * 90)
    print("RESULTS TABLE")
    print("=" * 90)
    print(all_results.to_string(index=False))

    os.makedirs("results/tables", exist_ok=True)
    os.makedirs("results/predictions", exist_ok=True)
    all_results.to_csv(RESULTS_TABLE_PATH, index=False)
    all_predictions.to_csv(PREDICTIONS_PATH, index=False)
    print(f"\nWrote {len(all_results)} rows to {RESULTS_TABLE_PATH}")
    print(f"Wrote {len(all_predictions)} rows to {PREDICTIONS_PATH}")

    test_fold_ordering()
    test_imputer_median_matches_training()
    test_baseline_accuracy_equals_test_home_win_share()

    report(all_results)
