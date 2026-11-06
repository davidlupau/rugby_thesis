"""
Hyperparameter tuning, then one refit and one test.

1. Draws TUNING_N_DRAWS random settings per model from
   TUNING_SEARCH_SPACES (src/constants.py), with a fixed seed. The same
   list of settings is tried on feature sets A, B and C.
2. Scores every setting with the expanding-window folds
   (EXPANDING_WINDOW_FOLDS) on the 4 training seasons only: train s1 /
   validate s2, train s1+s2 / validate s3, train s1+s2+s3 / validate s4.
3. Keeps, per model and set, the setting with the best MEAN
   TUNING_SELECTION_METRIC (log loss) over the 3 validation seasons.
   The test season (2025-2026) never reaches the search: load_training_rows
   removes it first.
4. Refits that setting on all 4 training seasons (656 rows), predicts
   the 175 test matches once, and scores them with compute_metrics and
   bootstrap_intervals from final_evaluation.py.

Writes:
    results/tables/tuning_validation_scores.csv   (tracked)  every draw
    results/tables/tuned_models_results.csv       (tracked)  test results
    results/tables/best_params.json               (tracked)  for Stacking/Voting
    results/predictions/tuned_models_predictions.csv (gitignored)

Does not touch the default-model results.

Run (search + refit + tests) with:

    python3 -m src.analysis.tune_models
"""

import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.analysis.feature_sets import load_features
from src.analysis.final_evaluation import (
    METRIC_NAMES, bootstrap_intervals, compute_metrics, final_split_masks,
)
from src.analysis.train_models import tuned_model
from src.constants import (
    EXPANDING_WINDOW_FOLDS, FINAL_SPLIT, N_TEST_MATCHES, N_TRAIN_MATCHES, SEASONS,
    TUNING_N_DRAWS, TUNING_RANDOM_STATE, TUNING_SEARCH_SPACES, TUNING_SELECTION_METRIC,
)

VALIDATION_SCORES_PATH = "results/tables/tuning_validation_scores.csv"
RESULTS_TABLE_PATH = "results/tables/tuned_models_results.csv"
BEST_PARAMS_PATH = "results/tables/best_params.json"
PREDICTIONS_PATH = "results/predictions/tuned_models_predictions.csv"

PARAMS_LABEL = "tuned"
MODEL_NAMES = ["random_forest", "xgboost", "lightgbm", "logreg"]
FEATURE_SET_NAMES = ["A", "B", "C"]

# True = lower is better. Accuracy is left out on purpose: it is never
# used to choose a setting.
LOWER_IS_BETTER = {"log_loss": True, "roc_auc": False, "kappa": False}

# Draws run in parallel (one process per CPU); each model itself uses one
# core, so the two levels of parallelism never compete.
N_JOBS = -1


# ---------------------------------------------------------------------------
# Random draws
# ---------------------------------------------------------------------------

def _draw_value(rng: np.random.Generator, spec: tuple):
    """One random value from a search-space entry (fixed, choice, int, uniform or log_uniform)."""
    kind = spec[0]
    if kind == "fixed":
        return spec[1]
    if kind == "choice":
        return spec[1][int(rng.integers(len(spec[1])))]
    if kind == "int":
        return int(rng.integers(spec[1], spec[2] + 1))
    if kind == "uniform":
        return float(rng.uniform(spec[1], spec[2]))
    if kind == "log_uniform":
        return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    raise ValueError(f"unknown search-space kind {kind!r}")


def draw_settings(model_name: str) -> list[dict]:
    """TUNING_N_DRAWS settings for one model. Same seed -> same list, every call."""
    rng = np.random.default_rng(TUNING_RANDOM_STATE)
    space = TUNING_SEARCH_SPACES[model_name]
    return [{name: _draw_value(rng, spec) for name, spec in space.items()}
            for _ in range(TUNING_N_DRAWS)]


def setting_text(params: dict) -> str:
    """A setting as sorted JSON text, for the output tables."""
    return json.dumps(params, sort_keys=True)


# ---------------------------------------------------------------------------
# Search on the training seasons
# ---------------------------------------------------------------------------

def load_training_rows(set_name: str):
    """X, y, meta of the 4 training seasons only -- the test rows are cut off here."""
    X, y, meta = load_features(set_name)
    train_mask, _ = final_split_masks(meta)
    return (X[train_mask].reset_index(drop=True), y[train_mask].reset_index(drop=True),
            meta[train_mask].reset_index(drop=True))


def score_setting(model_name: str, params: dict, X, y, meta) -> dict:
    """The metrics of one setting on each validation season."""
    scores = {}
    for fold in EXPANDING_WINDOW_FOLDS:
        train_mask = meta["season"].isin(fold["train_seasons"])
        val_mask = meta["season"] == fold["validation_season"]
        model = tuned_model(model_name, params)
        model.fit(X[train_mask], y[train_mask])
        p_home_win = model.predict_proba(X[val_mask])[:, 1]
        scores[fold["validation_season"]] = compute_metrics(y[val_mask], p_home_win)
    return scores


def search(model_name: str, set_name: str, settings: list[dict]) -> tuple[pd.DataFrame, set]:
    """
    Scores every setting on one feature set. Returns (one row per draw,
    match_ids of every row the search saw) -- the latter is checked
    against the test match_ids in the tests.
    """
    X, y, meta = load_training_rows(set_name)
    seen_ids = set()
    for fold in EXPANDING_WINDOW_FOLDS:
        used = meta["season"].isin(fold["train_seasons"] + [fold["validation_season"]])
        seen_ids |= set(meta.loc[used, "match_id"])

    jobs = (delayed(score_setting)(model_name, params, X, y, meta) for params in settings)
    rows = []
    label = f"{model_name} / set {set_name}"
    for draw_id, (params, scores) in enumerate(
        zip(settings, Parallel(n_jobs=N_JOBS, return_as="generator")(jobs)), start=1
    ):
        row = {"model": model_name, "set": set_name, "draw_id": draw_id, "setting": setting_text(params)}
        for season, metrics in scores.items():
            row[f"log_loss_{season}"] = metrics["log_loss"]
        row["mean_log_loss"] = np.mean([m["log_loss"] for m in scores.values()])
        if TUNING_SELECTION_METRIC != "log_loss":
            row[f"mean_{TUNING_SELECTION_METRIC}"] = np.mean(
                [m[TUNING_SELECTION_METRIC] for m in scores.values()])
        rows.append(row)
        print(f"\r  {label:<24} draw {draw_id:>3}/{len(settings)}", end="", flush=True)
    print()
    return pd.DataFrame(rows), seen_ids


def pick_best(draws: pd.DataFrame) -> pd.Series:
    """The draw with the best mean selection metric (first one on a tie)."""
    column = f"mean_{TUNING_SELECTION_METRIC}"
    idx = draws[column].idxmin() if LOWER_IS_BETTER[TUNING_SELECTION_METRIC] else draws[column].idxmax()
    return draws.loc[idx]


# ---------------------------------------------------------------------------
# One refit on all training seasons, one prediction of the test season
# ---------------------------------------------------------------------------

def refit_and_test(model_name: str, set_name: str, params: dict) -> tuple[dict, pd.DataFrame]:
    """Refit one setting on all training seasons and score the test season once. Returns (results_row, predictions)."""
    X, y, meta = load_features(set_name)
    train_mask, test_mask = final_split_masks(meta)

    model = tuned_model(model_name, params, n_jobs=N_JOBS)
    model.fit(X[train_mask], y[train_mask])
    p_home_win = model.predict_proba(X[test_mask])[:, 1]
    y_test = y[test_mask].to_numpy()

    metrics = compute_metrics(y_test, p_home_win)
    intervals, n_skipped = bootstrap_intervals(y_test, p_home_win)

    row = {"model": model_name, "set": set_name, "params": PARAMS_LABEL,
           "n_train": int(train_mask.sum()), "n_test": int(test_mask.sum())}
    for name in METRIC_NAMES:
        row[name] = metrics[name]
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = intervals[name]
    row["n_bootstrap_skipped"] = n_skipped

    predictions = pd.DataFrame({
        "match_id": meta.loc[test_mask, "match_id"].values,
        "season": meta.loc[test_mask, "season"].values,
        "model": model_name, "set": set_name, "params": PARAMS_LABEL,
        "y_true": y_test, "p_home_win": p_home_win,
    })
    return row, predictions


def run_all():
    """Search, pick and test every model on every set. Returns (draws, results, predictions, best_params, seen_ids)."""
    if TUNING_SELECTION_METRIC not in LOWER_IS_BETTER:
        raise ValueError(f"TUNING_SELECTION_METRIC must be one of {list(LOWER_IS_BETTER)}, "
                         f"got {TUNING_SELECTION_METRIC!r}")

    all_draws, seen_ids, rows, preds, best_params = [], set(), [], [], {}
    for model_name in MODEL_NAMES:
        settings = draw_settings(model_name)
        best_params[model_name] = {}
        for set_name in FEATURE_SET_NAMES:
            draws, ids = search(model_name, set_name, settings)
            all_draws.append(draws)
            seen_ids |= ids

            best = pick_best(draws)
            params = settings[int(best["draw_id"]) - 1]
            best_params[model_name][set_name] = params

            row, pred = refit_and_test(model_name, set_name, params)
            row["mean_validation_log_loss"] = best["mean_log_loss"]
            row["best_draw_id"] = int(best["draw_id"])
            row["best_setting"] = setting_text(params)
            rows.append(row)
            preds.append(pred)

    return (pd.concat(all_draws, ignore_index=True), pd.DataFrame(rows),
            pd.concat(preds, ignore_index=True), best_params, seen_ids)


# ---------------------------------------------------------------------------
# Tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_outputs(draws: pd.DataFrame, results: pd.DataFrame, seen_ids: set) -> None:
    print("\n" + "=" * 90)
    print("TESTS")
    print("=" * 90)

    # (1) TUNING_N_DRAWS draws per model and set.
    counts = draws.groupby(["model", "set"]).size()
    print(f"  (1) draws per model and set: min {counts.min()}, max {counts.max()}, "
          f"expected {TUNING_N_DRAWS}, groups {len(counts)}")
    assert len(counts) == len(MODEL_NAMES) * len(FEATURE_SET_NAMES)
    assert (counts == TUNING_N_DRAWS).all(), "FAIL: a model/set does not have TUNING_N_DRAWS draws."

    # (2) Every validation season comes strictly after its training seasons,
    # checked on the season order and on the actual match dates.
    _, _, meta = load_training_rows("A")
    for i, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        val_idx = SEASONS.index(fold["validation_season"])
        assert all(SEASONS.index(s) < val_idx for s in fold["train_seasons"]), f"FAIL: fold {i} season order."
        last_train = pd.to_datetime(meta.loc[meta["season"].isin(fold["train_seasons"]), "match_date"]).max()
        first_val = pd.to_datetime(meta.loc[meta["season"] == fold["validation_season"], "match_date"]).min()
        print(f"  (2) fold {i}: last training match {last_train.date()} < first validation match {first_val.date()}")
        assert last_train < first_val, f"FAIL: fold {i} validation rows are not after its training rows."

    # (3) The search never saw a test row: compared on match_id.
    _, _, full_meta = load_features("A")
    _, test_mask = final_split_masks(full_meta)
    test_ids = set(full_meta.loc[test_mask, "match_id"])
    overlap = seen_ids & test_ids
    print(f"  (3) rows seen by the search {len(seen_ids)}, test rows {len(test_ids)}, overlap {len(overlap)}")
    assert len(test_ids) == N_TEST_MATCHES
    assert not overlap, "FAIL: the search used test rows."
    assert len(seen_ids) == N_TRAIN_MATCHES, "FAIL: the search did not use exactly the 656 training rows."
    assert FINAL_SPLIT["test_season"] not in {f["validation_season"] for f in EXPANDING_WINDOW_FOLDS}

    # (4) Same list of settings for every feature set.
    for model_name in MODEL_NAMES:
        lists = [draws[(draws["model"] == model_name) & (draws["set"] == s)].sort_values("draw_id")["setting"].tolist()
                 for s in FEATURE_SET_NAMES]
        assert lists[0] == lists[1] == lists[2], f"FAIL: {model_name} draws differ between sets."
    print("  (4) same settings for sets A, B and C: OK for every model")

    assert (results["n_test"] == N_TEST_MATCHES).all() and (results["n_train"] == N_TRAIN_MATCHES).all()
    print("  PASS")


if __name__ == "__main__":
    start = time.time()
    draws, results, predictions, best_params, seen_ids = run_all()
    run_time = time.time() - start

    os.makedirs(os.path.dirname(RESULTS_TABLE_PATH), exist_ok=True)
    os.makedirs(os.path.dirname(PREDICTIONS_PATH), exist_ok=True)
    draws.to_csv(VALIDATION_SCORES_PATH, index=False)
    results.to_csv(RESULTS_TABLE_PATH, index=False)
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    with open(BEST_PARAMS_PATH, "w") as f:
        json.dump(best_params, f, indent=2)

    print("=" * 90)
    print("TUNED MODELS -- selection on mean validation log loss, test season scored once")
    print("=" * 90)
    print(results[["model", "set", "mean_validation_log_loss", *METRIC_NAMES]].round(4).to_string(index=False))
    print(f"\nWrote {len(draws)} rows to {VALIDATION_SCORES_PATH}")
    print(f"Wrote {len(results)} rows to {RESULTS_TABLE_PATH}")
    print(f"Wrote {len(predictions)} rows to {PREDICTIONS_PATH}")
    print(f"Wrote {BEST_PARAMS_PATH}")

    test_outputs(draws, results, seen_ids)
    print(f"\nTotal run time: {run_time / 60:.1f} min ({run_time:.0f} s)")
