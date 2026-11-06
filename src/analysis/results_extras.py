"""
Small additions for the results and discussion chapters. Nothing is
refitted on the test season; test numbers come from saved predictions
and result tables.

1. Paired bootstrap "ensemble_minus_logreg": for each set, random_forest,
   xgboost, lightgbm, voting and stacking minus logreg (AUC, log loss),
   with the same resamples as final_results.py. Appended to
   results/tables/paired_differences.csv; the existing rows are not
   recomputed and are checked to be unchanged.
2. results/tables/validation_baseline.csv: log loss of the constant
   prediction (training home-win share of the fold) on each validation
   season, next to the validation log loss of each model's best setting
   on set C (from tuning_validation_scores.csv).
3. results/tables/feature_descriptives.csv: how often absence, playoff
   and European congestion are "on", in the training and test seasons.
4. Figures (results/figures/, PNG, 200 dpi, black and white friendly):
   fig_log_loss.png, fig_auc.png, fig_set_differences.png. Every plotted
   value is read from final_results.csv / paired_differences.csv and
   checked against them after drawing.

Run AFTER final_results.py (which rewrites paired_differences.csv
without the appended rows):

    python3 -m src.analysis.final_results
    python3 -m src.analysis.results_extras
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402

from src.analysis.feature_sets import load_features  # noqa: E402
from src.analysis.final_evaluation import CI_PERCENTILES, final_split_masks  # noqa: E402
from src.analysis.final_results import (  # noqa: E402
    FINAL_RESULTS_PATH, METRIC_FUNCTIONS, PAIRED_PATH, load_all, resample_indices, test_matrix,
)
from src.constants import (  # noqa: E402
    EXPANDING_WINDOW_FOLDS, N_TEST_MATCHES, N_TRAIN_MATCHES, PAIRED_BOOTSTRAP_METRICS,
)

TUNED_RESULTS_PATH = "results/tables/tuned_models_results.csv"
VALIDATION_SCORES_PATH = "results/tables/tuning_validation_scores.csv"
VALIDATION_BASELINE_PATH = "results/tables/validation_baseline.csv"
DESCRIPTIVES_PATH = "results/tables/feature_descriptives.csv"
FIGURES_DIR = "results/figures"
DPI = 200

NEW_COMPARISON = "ensemble_minus_logreg"
REFERENCE_MODEL = "logreg"
OTHER_MODELS = ["random_forest", "xgboost", "lightgbm", "voting", "stacking"]
TUNED_MODELS = ["random_forest", "xgboost", "lightgbm", "logreg"]
SETS = ["A", "B", "C"]
FIGURE_MODELS = ["baseline_home", "logreg", "random_forest", "xgboost", "lightgbm", "voting", "stacking"]
RQ_MODELS = ["logreg", "random_forest", "xgboost", "lightgbm", "voting", "stacking"]

# Black-and-white print: one marker shape per set, filled / open / grey.
SET_STYLE = {
    "A": dict(marker="o", color="black", markerfacecolor="black"),
    "B": dict(marker="s", color="black", markerfacecolor="white"),
    "C": dict(marker="^", color="dimgray", markerfacecolor="dimgray"),
}


def read_csv(path: str) -> pd.DataFrame:
    """Read a results table with its text values and exact floats intact."""
    # keep_default_na=False keeps the baseline's set "n/a" as text;
    # round_trip reads every float back exactly as it was written.
    return pd.read_csv(path, keep_default_na=False, float_precision="round_trip")


# ---------------------------------------------------------------------------
# 1. Ensemble (and tree models) minus logreg
# ---------------------------------------------------------------------------

def append_ensemble_minus_logreg() -> pd.DataFrame:
    """Item 1 of the module docstring. Appends the new rows to paired_differences.csv and returns them."""
    with open(PAIRED_PATH) as f:
        lines = f.read().splitlines()
    # Old lines as raw text (header + every row not from an earlier run of this step).
    old_lines = [lines[0]] + [l for l in lines[1:] if not l.startswith(NEW_COMPARISON + ",")]
    existing = read_csv(PAIRED_PATH)
    old = existing[existing["comparison"] != NEW_COMPARISON].reset_index(drop=True)

    _, preds = load_all()  # also re-checks every prediction file against its table
    y, probs = test_matrix(preds)
    resamples = resample_indices(y)

    rows = []
    for set_name in SETS:
        ref = probs[(REFERENCE_MODEL, set_name)]
        for model in OTHER_MODELS:
            p = probs[(model, set_name)]
            for metric in PAIRED_BOOTSTRAP_METRICS:
                f = METRIC_FUNCTIONS[metric]
                diff = np.array([f(y[i], p[i]) - f(y[i], ref[i]) for i in resamples])
                low, high = np.percentile(diff, CI_PERCENTILES)
                rows.append({
                    "comparison": NEW_COMPARISON, "model": model, "set_1": set_name, "set_2": set_name,
                    "metric": metric, "mean_diff": diff.mean(), "ci_low": low, "ci_high": high,
                    "interval_excludes_zero": bool(low > 0 or high < 0),
                })
    new = pd.DataFrame(rows, columns=old.columns)
    pd.concat([old, new], ignore_index=True).to_csv(PAIRED_PATH, index=False)

    # Check: the old rows are unchanged, character for character.
    with open(PAIRED_PATH) as f:
        written = f.read().splitlines()
    assert written[:len(old_lines)] == old_lines, "FAIL: an existing paired row changed."
    assert len(written) == len(old_lines) + len(new)
    print(f"  check: {len(old)} existing paired rows unchanged, {len(new)} rows appended")
    return new


# ---------------------------------------------------------------------------
# 2. Constant baseline on the validation folds vs best tuned setting (set C)
# ---------------------------------------------------------------------------

def validation_baseline() -> pd.DataFrame:
    """Item 2 of the module docstring: one row per validation season, plus a mean row."""
    X, y, meta = load_features("C")
    train_mask, _ = final_split_masks(meta)
    y, meta = y[train_mask], meta[train_mask]  # training seasons only

    tuned = read_csv(TUNED_RESULTS_PATH)
    draws = read_csv(VALIDATION_SCORES_PATH)
    best = {}
    for model in TUNED_MODELS:
        draw_id = int(tuned[(tuned["model"] == model) & (tuned["set"] == "C")]["best_draw_id"].iloc[0])
        best[model] = draws[(draws["model"] == model) & (draws["set"] == "C") & (draws["draw_id"] == draw_id)].iloc[0]

    rows = []
    for i, fold in enumerate(EXPANDING_WINDOW_FOLDS, start=1):
        share = float(y[meta["season"].isin(fold["train_seasons"])].mean())
        y_val = y[meta["season"] == fold["validation_season"]]
        row = {
            "fold": str(i), "validation_season": fold["validation_season"], "n_validation": len(y_val),
            "train_home_win_share": share,
            "baseline_log_loss": log_loss(y_val, np.full(len(y_val), share), labels=[0, 1]),
        }
        for model in TUNED_MODELS:
            row[f"{model}_C_log_loss"] = best[model][f"log_loss_{fold['validation_season']}"]
        rows.append(row)
    table = pd.DataFrame(rows)

    mean_row = {"fold": "mean", "validation_season": "", "n_validation": int(table["n_validation"].sum()),
                "train_home_win_share": np.nan, "baseline_log_loss": table["baseline_log_loss"].mean()}
    for model in TUNED_MODELS:
        mean_row[f"{model}_C_log_loss"] = table[f"{model}_C_log_loss"].mean()
        # Must equal the mean saved by the tuning run.
        assert np.isclose(mean_row[f"{model}_C_log_loss"], best[model]["mean_log_loss"])
    return pd.concat([table, pd.DataFrame([mean_row])], ignore_index=True)


# ---------------------------------------------------------------------------
# 3. Descriptives of absence, playoff and European congestion
# ---------------------------------------------------------------------------

def feature_descriptives() -> pd.DataFrame:
    """Item 3 of the module docstring: one row per split and feature."""
    X, _, meta = load_features("C")
    train_mask, test_mask = final_split_masks(meta)
    assert train_mask.sum() == N_TRAIN_MATCHES and test_mask.sum() == N_TEST_MATCHES

    rows = []
    for split, mask in [("train", train_mask), ("test", test_mask)]:
        x = X[mask]
        n = len(x)

        absence = x[["home_absence_coefficient", "away_absence_coefficient"]]
        nonzero = absence.to_numpy().ravel()
        nonzero = nonzero[nonzero > 0]  # every non-zero team value, home and away pooled
        n_on = int((absence > 0).any(axis=1).sum())
        rows.append({"split": split, "feature": "absence: home or away > 0", "n_matches": n,
                     "n_matches_on": n_on, "share_on": n_on / n,
                     "n_nonzero_values": len(nonzero),
                     "median_nonzero": np.median(nonzero), "max_nonzero": nonzero.max()})

        n_on = int((x["is_playoff"] == 1).sum())
        rows.append({"split": split, "feature": "is_playoff = 1", "n_matches": n,
                     "n_matches_on": n_on, "share_on": n_on / n})

        euro = x[["home_euro_congestion", "away_euro_congestion"]]
        n_on = int((euro == 1).any(axis=1).sum())
        rows.append({"split": split, "feature": "euro congestion: home or away = 1", "n_matches": n,
                     "n_matches_on": n_on, "share_on": n_on / n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Figures -- every value comes from the csv files; checked after drawing
# ---------------------------------------------------------------------------

def _plotted_points(ax) -> list[tuple[float, float, float]]:
    """(y, ci_low, ci_high) of every vertical errorbar drawn on ax, in drawing order."""
    points = []
    for container in ax.containers:
        y = container.lines[0].get_ydata()
        segments = container.lines[2][0].get_segments()
        for yi, seg in zip(y, segments):
            points.append((float(yi), float(seg[0][1]), float(seg[1][1])))
    return points


def fig_metric(metric: str, label: str, reference: float, filename: str) -> None:
    """Save one figure: `metric` with 95% intervals per model and set, the baseline, and a dashed line at `reference`."""
    results = read_csv(FINAL_RESULTS_PATH)
    base = results[results["model"] == "baseline_home"].iloc[0]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    offsets = {"A": -0.22, "B": 0.0, "C": 0.22}
    expected = []
    for set_name in SETS:
        sub = results[results["set"] == set_name].set_index("model").loc[FIGURE_MODELS[1:]]
        x = np.arange(1, len(FIGURE_MODELS)) + offsets[set_name]
        yerr = [sub[metric] - sub[f"{metric}_ci_low"], sub[f"{metric}_ci_high"] - sub[metric]]
        ax.errorbar(x, sub[metric], yerr=yerr, linestyle="none", capsize=3, markersize=6,
                    label=f"set {set_name}", **SET_STYLE[set_name])
        expected += list(zip(sub[metric], sub[f"{metric}_ci_low"], sub[f"{metric}_ci_high"]))

    ax.errorbar([0], [base[metric]], yerr=[[base[metric] - base[f"{metric}_ci_low"]],
                                           [base[f"{metric}_ci_high"] - base[metric]]],
                linestyle="none", capsize=3, marker="D", color="black", markerfacecolor="lightgray",
                markersize=6, label="baseline")
    expected.append((base[metric], base[f"{metric}_ci_low"], base[f"{metric}_ci_high"]))
    ax.axhline(reference, color="black", linestyle="--", linewidth=1)

    ax.set_xticks(range(len(FIGURE_MODELS)))
    ax.set_xticklabels([m.replace("_home", "").replace("_", " ") for m in FIGURE_MODELS])
    ax.set_ylabel(label)
    ax.set_title(f"Test season 2025-26 ({N_TEST_MATCHES} matches), 95% bootstrap intervals")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", color="lightgray", linewidth=0.5)
    fig.tight_layout()

    assert np.allclose(_plotted_points(ax), expected), f"FAIL: {filename} values differ from the csv."
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=DPI)
    plt.close(fig)


def fig_set_differences(filename: str) -> None:
    """Save the two-panel figure of the RQ2 and RQ3 paired differences in test log loss."""
    paired = read_csv(PAIRED_PATH)
    paired = paired[paired["metric"] == "log_loss"]
    panels = [("RQ2: B - A", "RQ2: set B minus set A"), ("RQ3: C - B", "RQ3: set C minus set B")]

    # Same x scale in both panels, so the two RQs can be compared by eye.
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, sharex=True)
    for ax, (comparison, title) in zip(axes, panels):
        sub = paired[paired["comparison"] == comparison].set_index("model").loc[RQ_MODELS]
        y = np.arange(len(RQ_MODELS))[::-1]
        xerr = [sub["mean_diff"] - sub["ci_low"], sub["ci_high"] - sub["mean_diff"]]
        ax.errorbar(sub["mean_diff"], y, xerr=xerr, linestyle="none", marker="o", color="black",
                    capsize=3, markersize=5)
        ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([m.replace("_", " ") for m in RQ_MODELS])
        ax.set_title(title)
        ax.set_xlabel("difference in test log loss\n(negative = later set better)")
        ax.grid(axis="x", color="lightgray", linewidth=0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))

        # Check: plotted x values and interval ends equal the csv.
        c = ax.containers[0]
        segs = c.lines[2][0].get_segments()
        plotted = [(float(xi), float(s[0][0]), float(s[1][0])) for xi, s in zip(c.lines[0].get_xdata(), segs)]
        assert np.allclose(plotted, list(zip(sub["mean_diff"], sub["ci_low"], sub["ci_high"]))), \
            f"FAIL: {filename} {comparison} values differ from the csv."
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    pd.set_option("display.width", 200)

    new = append_ensemble_minus_logreg()
    print("\n(1) ensemble_minus_logreg")
    print(new.round(4).to_string(index=False))

    vb = validation_baseline()
    vb.to_csv(VALIDATION_BASELINE_PATH, index=False)
    print("\n(2) validation baseline vs best setting on set C (log loss)")
    print(vb.round(4).to_string(index=False))

    desc = feature_descriptives()
    desc.to_csv(DESCRIPTIVES_PATH, index=False)
    print("\n(3) feature descriptives")
    print(desc.round(4).to_string(index=False))

    results = read_csv(FINAL_RESULTS_PATH)
    baseline_log_loss = float(results.loc[results["model"] == "baseline_home", "log_loss"].iloc[0])
    fig_metric("log_loss", "test log loss (lower is better)", baseline_log_loss, "fig_log_loss.png")
    fig_metric("roc_auc", "test ROC AUC (higher is better)", 0.5, "fig_auc.png")
    fig_set_differences("fig_set_differences.png")
    print("\n(4) figures checked against the csv files and written to", FIGURES_DIR)
