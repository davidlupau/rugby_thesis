"""
Define the three nested feature sets (A/B/C), the classification target,
and the loader models will actually use -- plus guard tests that make any
future new column on top14_features.csv force an explicit decision
instead of silently landing in or out of a feature set.

Read-only on data/final/top14_features.csv. Does not modify it, and does
not modify build_rolling_features.py or any constant it owns -- ROLL_STATS/
FEATURES_A/B/C/EXCLUDED all live in src/constants.py (added 2026-10), kept
in sync with the rolling module's actual output columns by guard tests
here, not by a shared import (see constants.py's ROLL_STATS docstring).

Feature sets (src/constants.py):
    FEATURES_A (54) -- team performance: rolling stats, form, position.
    FEATURES_B (68) -- A + context: fixture congestion, travel, stakes,
                       venue, weather, playoff flag.
    FEATURES_C (70) -- B + absence: the international call-up absence
                       coefficient.
    FEATURES_EXCLUDED (60) -- everything else: identifiers/dates, the
                       target-adjacent columns, and every raw per-match
                       statistic (the match's own numbers, never a
                       feature of that same match).

Target: target_home_win = 1 if result == "home_win", else 0 -- draws
count as 0 (binary "home win vs. not", not a three-class target).

load_features(set_name) returns (X, y, meta): X is the feature matrix for
"A"/"B"/"C" only (never match identifiers), y is target_home_win, meta is
match_id/match_date/season/round/home_team/away_team in the SAME row
order as X and y, kept separate so it is never mistaken for a feature --
intended for a later step to split by season.

Run standalone (tests + report, no file writes) with:

    python3 -m src.analysis.feature_sets
"""

import pandas as pd

from src.constants import FEATURES_A, FEATURES_B, FEATURES_C, FEATURES_EXCLUDED
from src.utils import load_dataset

INPUT_FOLDER = "final"
INPUT_FILE = "top14_features.csv"

FEATURE_SETS = {"A": FEATURES_A, "B": FEATURES_B, "C": FEATURES_C}

META_COLUMNS = ["match_id", "match_date", "season", "round", "home_team", "away_team"]


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds target_home_win (1 if result == "home_win", else 0 -- a draw or
    an away win both count as 0) to a copy of df, returned.
    """
    df = df.copy()
    df["target_home_win"] = (df["result"] == "home_win").astype(int)
    return df


def load_features(set_name: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Loads top14_features.csv read-only and returns (X, y, meta) for
    set_name in {"A", "B", "C"}:
        X    -- df[FEATURE_SETS[set_name]], original row order.
        y    -- target_home_win, same row order as X.
        meta -- match_id/match_date/season/round/home_team/away_team,
                same row order as X. Never part of X; kept separate so a
                later step can split by season without it being mistaken
                for a feature.
    """
    if set_name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {set_name!r}, expected one of {list(FEATURE_SETS)}")

    df = load_dataset(INPUT_FOLDER, INPUT_FILE)
    df = make_target(df)

    columns = FEATURE_SETS[set_name]
    X = df[columns].copy()
    y = df["target_home_win"].copy()
    meta = df[META_COLUMNS].copy()

    return X, y, meta


# ---------------------------------------------------------------------------
# Guard tests -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_columns_exist(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 1 -- every FEATURES_A/B/C/EXCLUDED column exists in top14_features.csv")
    print("=" * 90)

    file_cols = set(df.columns)
    for name, cols in {**FEATURE_SETS, "EXCLUDED": FEATURES_EXCLUDED}.items():
        missing = [c for c in cols if c not in file_cols]
        print(f"  FEATURES_{name}: {len(cols)} columns, missing from file: {missing}")
        assert not missing, f"FAIL: FEATURES_{name} names column(s) not in top14_features.csv: {missing}"
    print("  PASS: every named column exists.")


def test_nesting() -> None:
    print("\n" + "=" * 90)
    print("TEST 2 -- A subset of B, B subset of C")
    print("=" * 90)

    a_in_b = set(FEATURES_A) <= set(FEATURES_B)
    b_in_c = set(FEATURES_B) <= set(FEATURES_C)
    print(f"  set(FEATURES_A) <= set(FEATURES_B): {a_in_b}")
    print(f"  set(FEATURES_B) <= set(FEATURES_C): {b_in_c}")
    assert a_in_b, "FAIL: FEATURES_A is not a subset of FEATURES_B."
    assert b_in_c, "FAIL: FEATURES_B is not a subset of FEATURES_C."
    print("  PASS: A <= B <= C.")


def test_no_overlap_with_excluded() -> None:
    print("\n" + "=" * 90)
    print("TEST 3 -- no feature set overlaps FEATURES_EXCLUDED")
    print("=" * 90)

    excluded = set(FEATURES_EXCLUDED)
    for name, cols in FEATURE_SETS.items():
        overlap = set(cols) & excluded
        print(f"  FEATURES_{name} ∩ FEATURES_EXCLUDED: {sorted(overlap)}")
        assert not overlap, f"FAIL: FEATURES_{name} overlaps FEATURES_EXCLUDED on {overlap}."
    print("  PASS: no overlap for A, B, or C.")


def test_full_coverage(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 4 -- FEATURES_C | FEATURES_EXCLUDED covers every column, nothing else")
    print("=" * 90)

    file_cols = set(df.columns)
    union = set(FEATURES_C) | set(FEATURES_EXCLUDED)

    missing = file_cols - union
    extra = union - file_cols
    print(f"  file columns: {len(file_cols)} (expected 130)")
    print(f"  FEATURES_C ({len(FEATURES_C)}) | FEATURES_EXCLUDED ({len(FEATURES_EXCLUDED)}) = {len(union)} (expected 130)")
    print(f"  in file but not named anywhere: {sorted(missing)}")
    print(f"  named but not in file: {sorted(extra)}")
    assert not missing, (
        f"FAIL: {len(missing)} column(s) in top14_features.csv are not in FEATURES_C or "
        f"FEATURES_EXCLUDED -- a new column needs an explicit decision: {sorted(missing)}"
    )
    assert not extra, f"FAIL: {len(extra)} named column(s) don't exist in the file: {sorted(extra)}"
    assert len(union) == 130, f"FAIL: expected 130 columns total, got {len(union)}."
    print("  PASS: every column is accounted for exactly once, 70 + 60 = 130.")


FORBIDDEN_IN_X = set(FEATURES_EXCLUDED)


def test_x_never_leaks(set_name: str) -> None:
    print("\n" + "=" * 90)
    print(f"TEST 5 -- load_features({set_name!r})'s X contains none of FEATURES_EXCLUDED")
    print("=" * 90)

    X, y, meta = load_features(set_name)
    leaked = FORBIDDEN_IN_X & set(X.columns)
    print(f"  X columns: {len(X.columns)}")
    print(f"  FEATURES_EXCLUDED columns found in X: {sorted(leaked)}")
    assert not leaked, f"FAIL: X for set {set_name!r} contains excluded column(s): {sorted(leaked)}"
    assert "match_id" not in X.columns and "result" not in X.columns
    print(f"  PASS: X for set {set_name!r} is clean.")
    return X, y, meta


# ---------------------------------------------------------------------------
# Report (item 4) -- no imputation, read-only, printed only.
# ---------------------------------------------------------------------------

def report(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("REPORT")
    print("=" * 90)

    print("\n(a) column count per set")
    for name, cols in FEATURE_SETS.items():
        print(f"  FEATURES_{name}: {len(cols)} columns")

    df_t = make_target(df)
    print("\n(b) share of home wins")
    print(f"  overall: {df_t['target_home_win'].mean():.4f} ({df_t['target_home_win'].sum()}/{len(df_t)})")
    print("  per season:")
    per_season = df_t.groupby("season")["target_home_win"].agg(["mean", "sum", "count"])
    print(per_season.to_string())

    print("\n(c) rows with at least one NaN, per set (no imputation applied)")
    for name, cols in FEATURE_SETS.items():
        n_nan_rows = int(df[cols].isna().any(axis=1).sum())
        print(f"  FEATURES_{name}: {n_nan_rows} / {len(df)} rows have >=1 NaN among its {len(cols)} columns")


if __name__ == "__main__":
    source_df = load_dataset(INPUT_FOLDER, INPUT_FILE)

    test_columns_exist(source_df)
    test_nesting()
    test_no_overlap_with_excluded()
    test_full_coverage(source_df)
    for set_name in ("A", "B", "C"):
        test_x_never_leaks(set_name)

    report(source_df)
