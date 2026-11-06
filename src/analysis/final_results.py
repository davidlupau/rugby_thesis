"""
Final results table and paired bootstrap differences on the test season.

Nothing is refitted here: everything is read from saved predictions.
    baseline_home         results/predictions/default_models_predictions.csv
                          (the baseline has no settings, so its default run IS
                          its final run; the tuned run did not include it)
    4 tuned models        results/predictions/tuned_models_predictions.csv
    voting, stacking      results/predictions/ensemble_predictions.csv
Before use, the metrics recomputed from each prediction file are checked
(assert) against its results table.

Writes:
    results/tables/final_results.csv       one row per model and set, 4 metrics + intervals
    results/tables/paired_differences.csv  paired bootstrap differences (RQ1-RQ3)

Paired bootstrap: the same N_BOOTSTRAP resamples of the 175 test matches
(same seed and same draws as final_evaluation.bootstrap_intervals) are
used for every model. On each resample, metric(model_1) - metric(model_2)
is computed; mean_diff is the mean of those differences and the interval
is their 2.5 / 97.5 percentiles. For log loss a NEGATIVE difference
means model_1 is better; for AUC a POSITIVE one does.

Run (tables + tests) with:

    python3 -m src.analysis.final_results
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.analysis.final_evaluation import CI_PERCENTILES, METRIC_NAMES, N_BOOTSTRAP, compute_metrics
from src.constants import N_TEST_MATCHES, PAIRED_BOOTSTRAP_METRICS, RANDOM_STATE

SOURCES = [
    # (results table, predictions file, models to take)
    ("results/tables/default_models_results.csv", "results/predictions/default_models_predictions.csv",
     ["baseline_home"]),
    ("results/tables/tuned_models_results.csv", "results/predictions/tuned_models_predictions.csv",
     ["logreg", "random_forest", "xgboost", "lightgbm"]),
    ("results/tables/ensemble_results.csv", "results/predictions/ensemble_predictions.csv",
     ["voting", "stacking"]),
]
FINAL_RESULTS_PATH = "results/tables/final_results.csv"
PAIRED_PATH = "results/tables/paired_differences.csv"

# Models compared in the RQs (every model except the baseline).
MODELS = ["logreg", "random_forest", "xgboost", "lightgbm", "voting", "stacking"]
BASELINE = ("baseline_home", "n/a")

METRIC_FUNCTIONS = {
    "roc_auc": roc_auc_score,
    "log_loss": lambda y, p: log_loss(y, p, labels=[0, 1]),
}

RESULT_COLUMNS = ["model", "set", "params", "n_train", "n_test"] + [
    c for m in METRIC_NAMES for c in (m, f"{m}_ci_low", f"{m}_ci_high")
] + ["n_bootstrap_skipped"]


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(results rows, predictions), with every table checked against its predictions."""
    tables, preds = [], []
    for table_path, pred_path, models in SOURCES:
        table = pd.read_csv(table_path, keep_default_na=False)  # keep the baseline set "n/a" as text
        pred = pd.read_csv(pred_path, keep_default_na=False)
        table = table[table["model"].isin(models)]
        pred = pred[pred["model"].isin(models)]
        for _, row in table.iterrows():
            g = pred[(pred["model"] == row["model"]) & (pred["set"] == row["set"])]
            recomputed = compute_metrics(g["y_true"], g["p_home_win"])
            for name in METRIC_NAMES:
                assert np.isclose(recomputed[name], row[name]), \
                    f"FAIL: {row['model']}/{row['set']} {name} {recomputed[name]} != table {row[name]}"
        tables.append(table[RESULT_COLUMNS])
        preds.append(pred)
    return pd.concat(tables, ignore_index=True), pd.concat(preds, ignore_index=True)


def test_matrix(preds: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """y_test and {(model, set): P(home win)} in one common match order."""
    order = preds[(preds["model"] == BASELINE[0])]["match_id"].tolist()
    y = preds[(preds["model"] == BASELINE[0])].set_index("match_id").loc[order, "y_true"].to_numpy()
    probs = {}
    for (model, set_name), g in preds.groupby(["model", "set"]):
        g = g.set_index("match_id")
        assert sorted(g.index) == sorted(order), f"FAIL: {model}/{set_name} has other test rows."
        assert (g.loc[order, "y_true"].to_numpy() == y).all(), f"FAIL: {model}/{set_name} y_true differs."
        probs[(model, set_name)] = g.loc[order, "p_home_win"].to_numpy()
    return y, probs


def resample_indices(y: np.ndarray) -> list[np.ndarray]:
    """The same resamples as final_evaluation.bootstrap_intervals (same seed, same skips)."""
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    kept = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        kept.append(idx)
    return kept


def paired_differences(y, probs) -> tuple[pd.DataFrame, int]:
    """Paired bootstrap differences for every RQ comparison. Returns (table, number of resamples used)."""
    resamples = resample_indices(y)
    # Each model scored once per resample; differences are then paired by resample.
    scores = {key: {m: np.array([METRIC_FUNCTIONS[m](y[i], p[i]) for i in resamples])
                    for m in PAIRED_BOOTSTRAP_METRICS}
              for key, p in probs.items()}

    comparisons = []  # (comparison, model, (model_1, set_1), (model_2, set_2))
    for model in MODELS:
        comparisons.append(("RQ2: B - A", model, (model, "B"), (model, "A")))
    for model in MODELS:
        comparisons.append(("RQ3: C - B", model, (model, "C"), (model, "B")))
    for model in MODELS:
        comparisons.append(("RQ1: C - baseline", model, (model, "C"), BASELINE))
    for set_name in ["A", "B", "C"]:
        comparisons.append(("RQ1: stacking - voting", "stacking vs voting",
                            ("stacking", set_name), ("voting", set_name)))

    rows = []
    for comparison, model, key_1, key_2 in comparisons:
        for metric in PAIRED_BOOTSTRAP_METRICS:
            diff = scores[key_1][metric] - scores[key_2][metric]
            low, high = np.percentile(diff, CI_PERCENTILES)
            rows.append({
                "comparison": comparison, "model": model,
                "set_1": key_1[1], "set_2": key_2[1],
                "metric": metric, "mean_diff": diff.mean(), "ci_low": low, "ci_high": high,
                "interval_excludes_zero": bool(low > 0 or high < 0),
            })
    return pd.DataFrame(rows), len(resamples)


if __name__ == "__main__":
    start = time.time()
    results, preds = load_all()
    print(f"  check: metrics recomputed from the 3 prediction files match their tables ({len(results)} rows)")

    y, probs = test_matrix(preds)
    assert len(y) == N_TEST_MATCHES
    print(f"  check: same {N_TEST_MATCHES} test rows and y_true for all {len(probs)} model/set combinations")

    paired, n_resamples = paired_differences(y, probs)
    results.to_csv(FINAL_RESULTS_PATH, index=False)
    paired.to_csv(PAIRED_PATH, index=False)
    run_time = time.time() - start

    pd.set_option("display.width", 200)
    print("=" * 90)
    print("FINAL RESULTS")
    print("=" * 90)
    print(results[["model", "set", *METRIC_NAMES]].round(4).to_string(index=False))
    print("\n" + "=" * 90)
    print(f"PAIRED DIFFERENCES ({n_resamples} resamples)")
    print("=" * 90)
    print(paired.round(4).to_string(index=False))
    print(f"\nWrote {len(results)} rows to {FINAL_RESULTS_PATH}")
    print(f"Wrote {len(paired)} rows to {PAIRED_PATH}")
    print(f"Run time: {run_time:.0f} s")
