"""
Walking skeleton: one end-to-end expanding-window evaluation run, producing
the first results table every later model (including the eventual
ensembles) will plug into the same way. The goal here is a working
pipeline, not a good model.

Folds (src/constants.py EXPANDING_WINDOW_FOLDS):
    fold 1: train 2021-22,            test 2022-23
    fold 2: train 2021-22 to 2022-23, test 2023-24
    fold 3: train 2021-22 to 2023-24, test 2024-25
2025-26 is never named in a fold: it is the held-out test season of the
final split (src/constants.py FINAL_SPLIT -- train 2021-22 to 2024-25,
test 2025-26, split by season, never at random), run by run_final_split.
So far only the always-home-win baseline is scored on it.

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
from src.constants import (
    EXCLUDE_DRAWS_FROM_TARGET, EXPANDING_WINDOW_FOLDS, FINAL_SPLIT, N_TEST_DRAWS, N_TEST_HOME_WINS,
    N_TEST_MATCHES, N_TRAIN_DRAWS, N_TRAIN_MATCHES, SEASONS,
)
from src.utils import load_dataset

RESULTS_TABLE_PATH = "results/tables/skeleton_results.csv"
PREDICTIONS_PATH = "results/predictions/skeleton_predictions.csv"

METRIC_NAMES = ["accuracy", "balanced_accuracy", "roc_auc", "log_loss", "brier_score"]

# Only these are reported for the final split so far -- the other columns
# of the results table stay empty on its row.
FINAL_SPLIT_METRICS = ["accuracy", "log_loss"]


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
        test_mask = meta["season"] == fold["validation_season"]

        X_train, y_train = X[train_mask], y[train_mask]
        X_test, y_test = X[test_mask], y[test_mask]

        model = model_factory()
        model.fit(X_train, y_train)
        p_home_win = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, p_home_win)
        results_rows.append({
            "model": model_name, "set": set_name, "fold": fold_idx,
            "test_season": fold["validation_season"], **metrics,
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
    pooled_test_seasons = ",".join(f["validation_season"] for f in EXPANDING_WINDOW_FOLDS)
    results_rows.append({
        "model": model_name, "set": set_name, "fold": "pooled",
        "test_season": pooled_test_seasons, **pooled_metrics,
    })

    results = pd.DataFrame(results_rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    return results, predictions


def final_split_masks(meta: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Train/test row masks of FINAL_SPLIT -- chosen by season only, never at random."""
    train_mask = meta["season"].isin(FINAL_SPLIT["train_seasons"])
    test_mask = meta["season"] == FINAL_SPLIT["test_season"]
    return train_mask, test_mask


def run_final_split(model_factory, set_name: str) -> pd.DataFrame:
    """
    Fits one fresh model on the 4 training seasons and scores it on the
    held-out 2025-26 season. Returns one results row in the same columns
    as run_expanding_window (fold = "final"), with only FINAL_SPLIT_METRICS
    filled in.
    """
    X, y, meta = load_features(set_name)
    train_mask, test_mask = final_split_masks(meta)

    model = model_factory()
    model.fit(X[train_mask], y[train_mask])
    p_home_win = model.predict_proba(X[test_mask])[:, 1]

    metrics = compute_metrics(y[test_mask], p_home_win)
    row = {name: (metrics[name] if name in FINAL_SPLIT_METRICS else np.nan) for name in METRIC_NAMES}
    return pd.DataFrame([{
        "model": model_factory.__name__, "set": set_name, "fold": "final",
        "test_season": FINAL_SPLIT["test_season"], **row,
    }])


# ---------------------------------------------------------------------------
# Tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_fold_ordering() -> None:
    print("\n" + "=" * 90)
    print("TEST (a) -- every fold's training seasons are strictly earlier than its test season")
    print("=" * 90)

    for i, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        test_idx = SEASONS.index(fold["validation_season"])
        train_idxs = [SEASONS.index(s) for s in fold["train_seasons"]]
        ok = all(idx < test_idx for idx in train_idxs)
        print(f"  fold {i}: train {fold['train_seasons']} -> test {fold['validation_season']}: "
              f"{'OK' if ok else 'FAIL'}")
        assert ok, f"FAIL: fold {i} has a training season not strictly earlier than its test season."
    print("  PASS: every fold respects chronological ordering.")


def test_no_nan_reaches_logreg() -> None:
    print("\n" + "=" * 90)
    print("TEST (b) -- no empty value in X_train/X_test (sets A, B, C, every fold + final split),")
    print("            and logreg raises on an empty value instead of hiding it")
    print("=" * 90)

    for set_name in ("A", "B", "C"):
        X, _, meta = load_features(set_name)
        splits = [(f"fold {i}", meta["season"].isin(f["train_seasons"]), meta["season"] == f["validation_season"])
                  for i, f in enumerate(EXPANDING_WINDOW_FOLDS, start=1)]
        splits.append(("final", *final_split_masks(meta)))
        counts = []
        for name, train_mask, test_mask in splits:
            n_train_nan = int(X[train_mask].isna().sum().sum())
            n_test_nan = int(X[test_mask].isna().sum().sum())
            counts.append(f"{name} {n_train_nan}/{n_test_nan}")
            assert n_train_nan == 0 and n_test_nan == 0, \
                f"FAIL: set {set_name!r} {name} has empty values (train {n_train_nan}, test {n_test_nan})."
        print(f"  set {set_name} empty values train/test: {', '.join(counts)}")

    # sklearn's default behaviour, no custom check: StandardScaler passes
    # NaN through, LogisticRegression rejects it with a ValueError.
    X, y, meta = load_features("C")
    train_mask, test_mask = final_split_masks(meta)
    X_train, y_train = X[train_mask].copy(), y[train_mask]
    X_train.iloc[0, 0] = np.nan
    try:
        logreg().fit(X_train, y_train)
        raise AssertionError("FAIL: logreg().fit accepted an empty value.")
    except ValueError as err:
        print(f"  fit with 1 empty value         -> ValueError: {str(err).splitlines()[0]}")

    model = logreg().fit(X[train_mask], y_train)
    X_test = X[test_mask].iloc[[0]].copy()
    X_test.iloc[0, 0] = np.nan
    try:
        model.predict_proba(X_test)
        raise AssertionError("FAIL: predict_proba accepted an empty value.")
    except ValueError as err:
        print(f"  predict_proba with 1 empty value -> ValueError: {str(err).splitlines()[0]}")
    print("  PASS: no empty value reaches the model, and one that did would stop the run.")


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


def test_final_split_by_season() -> None:
    print("\n" + "=" * 90)
    print("TEST (d) -- final split: train = 4 seasons, test = 2025-26, by season, never random")
    print("=" * 90)

    features = load_dataset("final", "top14_features.csv")
    _, _, meta = load_features("A")
    train_mask, test_mask = final_split_masks(meta)
    results = meta["match_id"].map(features.set_index("match_id")["result"])

    n_train, n_test = int(train_mask.sum()), int(test_mask.sum())
    train_draws = int((results[train_mask] == "draw").sum())
    test_draws = int((results[test_mask] == "draw").sum())
    # After load_features() drops the no-history matches (src/constants.py).
    expected = {"train": (N_TRAIN_MATCHES, N_TRAIN_DRAWS), "test": (N_TEST_MATCHES, N_TEST_DRAWS)}
    if EXCLUDE_DRAWS_FROM_TARGET:
        expected = {"train": (N_TRAIN_MATCHES - N_TRAIN_DRAWS, 0), "test": (N_TEST_MATCHES - N_TEST_DRAWS, 0)}

    train_seasons = sorted(meta.loc[train_mask, "season"].unique())
    test_seasons = sorted(meta.loc[test_mask, "season"].unique())
    print(f"  train seasons: {train_seasons} -> {n_train} rows, {train_draws} draws "
          f"(expected {expected['train'][0]}, {expected['train'][1]})")
    print(f"  test seasons:  {test_seasons} -> {n_test} rows, {test_draws} draws "
          f"(expected {expected['test'][0]}, {expected['test'][1]})")

    assert train_seasons == FINAL_SPLIT["train_seasons"], "FAIL: training rows are not exactly the 4 training seasons."
    assert test_seasons == [FINAL_SPLIT["test_season"]], "FAIL: test rows are not exactly 2025-26."
    assert (n_train, train_draws) == expected["train"], "FAIL: wrong training row/draw count."
    assert (n_test, test_draws) == expected["test"], "FAIL: wrong test row/draw count."
    assert not (train_mask & test_mask).any(), "FAIL: a match is in both train and test."
    assert (train_mask | test_mask).all(), "FAIL: a match is in neither train nor test."
    # By season, not random: within any one season, either every row is in
    # train or none is -- no sampling inside a season.
    per_season = train_mask.groupby(meta["season"]).agg(["all", "any"])
    assert (per_season["all"] == per_season["any"]).all(), "FAIL: a season is split between train and test."
    test_idx = SEASONS.index(FINAL_SPLIT["test_season"])
    assert all(SEASONS.index(s) < test_idx for s in train_seasons), \
        "FAIL: a training season is not strictly earlier than the test season."
    print("  PASS: whole seasons only, train strictly before test, no overlap, nothing left out.")


def test_final_baseline() -> None:
    print("\n" + "=" * 90)
    print("TEST (e) -- always-home-win baseline on 2025-26: accuracy = test home-win share,")
    print("            log loss = hand log loss with the training home-win rate as the probability")
    print("=" * 90)

    row = run_final_split(baseline_home, "A").iloc[0]
    _, y, meta = load_features("A")
    train_mask, test_mask = final_split_masks(meta)
    p = y[train_mask].mean()
    y_test = y[test_mask].to_numpy()
    hand_accuracy = y_test.mean()
    hand_log_loss = -np.mean(y_test * np.log(p) + (1 - y_test) * np.log(1 - p))

    print(f"  training home-win rate p: {y[train_mask].sum()}/{train_mask.sum()} = {p:.4f} "
          f"(> 0.5, so every test match is predicted 'home win')")
    print(f"  accuracy: {row['accuracy']:.4f} = {row['accuracy']:.1%}  "
          f"(hand: {y_test.sum()}/{len(y_test)} = {hand_accuracy:.4f})")
    print(f"  log loss: {row['log_loss']:.4f}  (hand: {hand_log_loss:.4f})")
    assert p > 0.5
    assert abs(row["accuracy"] - hand_accuracy) < 1e-9, "FAIL: baseline accuracy != test home-win share."
    assert abs(row["log_loss"] - hand_log_loss) < 1e-9, "FAIL: baseline log loss != hand log loss."
    if not EXCLUDE_DRAWS_FROM_TARGET:
        assert (y_test.sum(), len(y_test)) == (N_TEST_HOME_WINS, N_TEST_MATCHES), \
            f"FAIL: expected {N_TEST_HOME_WINS} home wins in {N_TEST_MATCHES} test matches."
    print("  PASS: baseline matches the hand computation.")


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
        n_test = int((meta["season"] == fold["validation_season"]).sum())
        print(f"  fold {i}: train {fold['train_seasons']} ({n_train} rows), "
              f"test {fold['validation_season']} ({n_test} rows)")

    print("\n(c) home-win share per test season")
    test_seasons = [f["validation_season"] for f in EXPANDING_WINDOW_FOLDS]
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

    # Held-out 2025-26 season: always-home-win baseline only for now.
    final_baseline = run_final_split(baseline_home, "A")
    final_baseline["set"] = "n/a"
    all_results_parts.append(final_baseline)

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
    test_no_nan_reaches_logreg()
    test_baseline_accuracy_equals_test_home_win_share()
    test_final_split_by_season()
    test_final_baseline()

    report(all_results)
