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

Modelling rows: 831 of the 870 matches. load_features() drops the 39
matches with an empty value in the chosen set's columns -- the same 39
for A, B and C: 38 first-of-season matches (a team has no earlier match
that season, so its roll_/form/position features are empty) plus match_id
13 (see DROPPED_MATCH_REASONS in src/constants.py). No imputation.
Draws are removed as well only if the sensitivity switch
EXCLUDE_DRAWS_FROM_TARGET (src/constants.py, default False) is on.

load_features(set_name) returns (X, y, meta): X is the feature matrix for
"A"/"B"/"C" only (never match identifiers), y is target_home_win, meta is
match_id/match_date/season/round/home_team/away_team in the SAME row
order as X and y, kept separate so it is never mistaken for a feature --
intended for a later step to split by season.

Run standalone (tests + report; writes only
data/final/dropped_first_matches.csv, the record of the dropped matches)
with:

    python3 -m src.analysis.feature_sets
"""

import pandas as pd

import numpy as np

from src.constants import (
    DROPPED_MATCH_REASONS, EXCLUDE_DRAWS_FROM_TARGET, FEATURES_A, FEATURES_B, FEATURES_C,
    FEATURES_EXCLUDED, FINAL_SPLIT, FIRST_MATCH_REASON, N_TEST_DRAWS, N_TEST_HOME_WINS,
    N_TEST_MATCHES, N_TRAIN_DRAWS, N_TRAIN_HOME_WINS, N_TRAIN_MATCHES, ROLLING_WINDOW, ROLL_STATS,
)
from src.utils import load_dataset, save_to_csv

INPUT_FOLDER = "final"
INPUT_FILE = "top14_features.csv"
RAW_INPUT_FILE = "top14_complete.csv"

FEATURE_SETS = {"A": FEATURES_A, "B": FEATURES_B, "C": FEATURES_C}

META_COLUMNS = ["match_id", "match_date", "season", "round", "home_team", "away_team"]

DROPPED_FILE = "dropped_first_matches.csv"
DROPPED_COLUMNS = ["match_id", "season", "round", "home_team", "away_team", "reason"]


def make_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds target_home_win (1 if result == "home_win", else 0 -- a draw or
    an away win both count as 0) to a copy of df, returned.
    """
    df = df.copy()
    # Methodology decision: a binary "home win vs. not" target. The 18
    # draws (2%) are too few for a third class, so they count as 0 ("the
    # home side did not win") and all 870 matches stay in the data. Draws
    # also stay in the match history the roll_ features are built from --
    # a draw really happened and is part of each team's recent form.
    df["target_home_win"] = (df["result"] == "home_win").astype(int)
    return df


def missing_feature_rows(df: pd.DataFrame, columns: list) -> pd.Series:
    """True for every match with at least one empty value among columns."""
    return df[columns].isna().any(axis=1)


def first_of_season_match_ids(df: pd.DataFrame) -> set:
    """
    Independent of the feature values: walks each season's matches in
    date/kick-off order and returns the match_ids where at least one team
    has no earlier match in that season -- the matches whose rolling
    window is empty by construction.
    """
    ordered = df.sort_values(["season", "match_date", "match_time", "match_id"])
    seen, first = set(), set()
    for _, m in ordered.iterrows():
        home, away = (m["season"], m["home_team"]), (m["season"], m["away_team"])
        if home not in seen or away not in seen:
            first.add(m["match_id"])
        seen.update((home, away))
    return first


def load_features(set_name: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Loads top14_features.csv read-only and returns (X, y, meta) for
    set_name in {"A", "B", "C"}.

    A match is dropped when a team has no valid previous match that
    season: its rolling features (and, in round 1, form and position) are
    empty because there is no history to average -- 39 matches, see
    data/final/dropped_first_matches.csv. Nothing is imputed. The rule is
    "any empty value in the set's columns", and it removes the same 39
    matches for A, B and C, so every model is trained and scored on the
    same rows and results stay comparable.

        X    -- df[FEATURE_SETS[set_name]], original row order, no NaN.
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

    # Sensitivity run only (OFF by default). top14_features.csv was built
    # from the full history, so dropping draw ROWS here leaves every roll_
    # value untouched.
    if EXCLUDE_DRAWS_FROM_TARGET:
        df = df[df["result"] != "draw"].reset_index(drop=True)

    columns = FEATURE_SETS[set_name]
    df = df[~missing_feature_rows(df, columns)].reset_index(drop=True)

    X = df[columns].copy()
    y = df["target_home_win"].copy()
    meta = df[META_COLUMNS].copy()

    return X, y, meta


def dropped_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    The matches load_features() drops (same for A, B and C -- asserted in
    TEST 13), one row each with DROPPED_COLUMNS. reason is
    FIRST_MATCH_REASON for a first-of-season match, otherwise the
    hand-written DROPPED_MATCH_REASONS entry -- a dropped match with
    neither raises, so it can never be dropped without an explanation.
    """
    dropped = df[missing_feature_rows(df, FEATURES_A)].copy()
    first = first_of_season_match_ids(df)
    unexplained = sorted(set(dropped["match_id"]) - first - set(DROPPED_MATCH_REASONS))
    if unexplained:
        raise ValueError(
            f"match_id(s) {unexplained} have an empty feature but are not first-of-season "
            f"matches -- add a reason to DROPPED_MATCH_REASONS in src/constants.py."
        )
    dropped["reason"] = [
        FIRST_MATCH_REASON if mid in first else DROPPED_MATCH_REASONS[mid] for mid in dropped["match_id"]
    ]
    return dropped[DROPPED_COLUMNS].reset_index(drop=True)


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
# Draw-decision guard tests (2026-10) -- target_home_win is binary, draws
# count as 0, and draws are never removed: not from the 870 modelling
# rows, not from the history the roll_ features are built from. Expected
# counts shift only if EXCLUDE_DRAWS_FROM_TARGET is switched on.
# ---------------------------------------------------------------------------

N_MATCHES, N_DRAWS, N_HOME_WINS = 870, 18, 647

# Modelling rows after load_features() drops the no-history matches.
N_MODEL_ROWS = N_TRAIN_MATCHES + N_TEST_MATCHES
N_MODEL_DRAWS = N_TRAIN_DRAWS + N_TEST_DRAWS
N_MODEL_HOME_WINS = N_TRAIN_HOME_WINS + N_TEST_HOME_WINS


def test_modelling_rows_and_draws(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 6 -- the modelling table keeps every match with full features, draws included")
    print("=" * 90)

    _, _, meta = load_features("C")
    results = meta["match_id"].map(df.set_index("match_id")["result"])
    n_rows, n_draws = len(meta), int((results == "draw").sum())

    expected_rows = N_MODEL_ROWS - N_MODEL_DRAWS if EXCLUDE_DRAWS_FROM_TARGET else N_MODEL_ROWS
    expected_draws = 0 if EXCLUDE_DRAWS_FROM_TARGET else N_MODEL_DRAWS
    print(f"  EXCLUDE_DRAWS_FROM_TARGET = {EXCLUDE_DRAWS_FROM_TARGET}")
    print(f"  rows: {n_rows} (expected {expected_rows}), draws: {n_draws} (expected {expected_draws})")
    assert n_rows == expected_rows, f"FAIL: modelling table has {n_rows} rows, expected {expected_rows}."
    assert n_draws == expected_draws, f"FAIL: modelling table has {n_draws} draws, expected {expected_draws}."
    print("  PASS: row count and draw count match the decision.")


def test_target_counts(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 7 -- target_home_win counts, and every draw has target 0")
    print("=" * 90)

    _, y, meta = load_features("C")
    results = meta["match_id"].map(df.set_index("match_id")["result"])
    n_ones, n_zeros = int((y == 1).sum()), int((y == 0).sum())
    draw_targets = y[results == "draw"]

    expected_zeros = N_MODEL_ROWS - N_MODEL_HOME_WINS - (N_MODEL_DRAWS if EXCLUDE_DRAWS_FROM_TARGET else 0)
    print(f"  ones: {n_ones} (expected {N_MODEL_HOME_WINS}), zeros: {n_zeros} (expected {expected_zeros})")
    print(f"  draw rows: {len(draw_targets)}, their target values: {sorted(draw_targets.unique().tolist())}")
    assert n_ones == N_MODEL_HOME_WINS, f"FAIL: {n_ones} ones, expected {N_MODEL_HOME_WINS}."
    assert n_zeros == expected_zeros, f"FAIL: {n_zeros} zeros, expected {expected_zeros}."
    assert (draw_targets == 0).all(), "FAIL: at least one draw row has target_home_win != 0."
    print("  PASS: 1 = home win only; draws and away wins are 0.")


# The roll_ stats that can be recomputed by hand straight from the raw
# columns of top14_complete.csv. The 4 rate stats are left out (they need
# the per-match rate built first) -- the others are enough to show what
# the window contains.
_RATE_STATS = {"scrum_win_rate", "scrum_reset_rate", "lineout_win_rate", "tackle_success_rate"}
_DERIVED_STATS = {"points_scored", "points_conceded", "margin", "win_rate"}
HAND_STATS = [s for s in ROLL_STATS if s not in _RATE_STATS | _DERIVED_STATS] + sorted(_DERIVED_STATS)


def _team_histories(raw: pd.DataFrame) -> dict:
    """
    Independent of build_rolling_features.py: one plain list per (season,
    team) of that team's matches in date order (tie: match_id), each a
    dict of the team's own values for HAND_STATS plus its result. Built
    from every row of top14_complete.csv -- draws included.
    """
    histories = {}
    for _, m in raw.iterrows():
        for side, other in (("home", "away"), ("away", "home")):
            entry = {
                "match_id": m["match_id"], "side": side,
                "date": pd.to_datetime(m["match_date"]), "result": m["result"],
                "points_scored": m[f"{side}_score"], "points_conceded": m[f"{other}_score"],
                "margin": m[f"{side}_score"] - m[f"{other}_score"],
                "win_rate": 1 if m["result"] == f"{side}_win" else 0,
            }
            for stat in HAND_STATS:
                if stat not in _DERIVED_STATS:
                    entry[stat] = m[f"{side}_{stat}"]
            histories.setdefault((m["season"], m[f"{side}_team"]), []).append(entry)
    for hist in histories.values():
        hist.sort(key=lambda e: (e["date"], e["match_id"]))
    return histories


def _hand_mean(window: list, stat: str) -> float:
    """Mean of the non-NaN values in the window; NaN if there are none (= min_periods=1)."""
    values = [e[stat] for e in window if not pd.isna(e[stat])]
    return float(np.mean(values)) if values else np.nan


def _same(a, b) -> bool:
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(a - b) < 1e-9)


def test_rolling_window_includes_draws(raw: pd.DataFrame, features: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 8 -- roll_ features are built from the FULL history: a draw in the window counts")
    print("=" * 90)

    features_by_id = features.set_index("match_id")
    checked, mismatches, example = 0, [], None

    for (season, team), hist in _team_histories(raw).items():
        for pos, entry in enumerate(hist):
            window = hist[max(0, pos - ROLLING_WINDOW):pos]
            if not any(e["result"] == "draw" for e in window):
                continue
            checked += 1
            row = features_by_id.loc[entry["match_id"]]
            for stat in HAND_STATS:
                file_value = row[f"{entry['side']}_roll_{stat}"]
                if not _same(_hand_mean(window, stat), file_value):
                    mismatches.append((season, team, entry["match_id"], stat))
            if example is None and pos >= ROLLING_WINDOW:
                example = (season, team, entry, window, hist[:pos])

    season, team, entry, window, earlier = example
    stat = "points_scored"
    no_draw_window = [e for e in earlier if e["result"] != "draw"][-ROLLING_WINDOW:]
    file_value = features_by_id.loc[entry["match_id"], f"{entry['side']}_roll_{stat}"]
    print(f"  Example: {team}, {season}, match_id {entry['match_id']} ({entry['side']}), "
          f"{entry['date'].date()}")
    print(f"    previous {ROLLING_WINDOW} matches (match_id, result, {stat}):")
    for e in window:
        print(f"      {e['match_id']}  {e['result']:9s} {e[stat]}")
    print(f"    hand mean, draw kept in the window:   {_hand_mean(window, stat)}")
    print(f"    hand mean, if draws had been deleted:  {_hand_mean(no_draw_window, stat)}")
    print(f"    {entry['side']}_roll_{stat} in top14_features.csv: {file_value}")
    assert _same(_hand_mean(window, stat), file_value), "FAIL: example does not match the draw-kept window."
    assert not _same(_hand_mean(no_draw_window, stat), file_value), \
        "FAIL: example cannot tell the two windows apart -- pick another example."

    print(f"\n  team-matches whose previous {ROLLING_WINDOW} include a draw: {checked}, "
          f"stats checked on each: {len(HAND_STATS)}, mismatches: {len(mismatches)}")
    assert checked > 0, "FAIL: no team-match has a draw in its window -- nothing was tested."
    assert not mismatches, f"FAIL: hand mean != file value for {mismatches[:10]}"
    print("  PASS: every window with a draw matches the hand mean computed with the draw kept.")


def test_window_ends_at_previous_match(raw: pd.DataFrame, features: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 9 -- no roll_ feature uses the match's own statistics (window ends at the previous match)")
    print("=" * 90)

    features_by_id = features.set_index("match_id")
    checked, mismatches, would_differ_with_own = 0, [], 0

    for (season, team), hist in _team_histories(raw).items():
        for pos, entry in enumerate(hist):
            previous_only = hist[max(0, pos - ROLLING_WINDOW):pos]
            with_own = hist[max(0, pos - ROLLING_WINDOW + 1):pos + 1]
            row = features_by_id.loc[entry["match_id"]]
            for stat in HAND_STATS:
                file_value = row[f"{entry['side']}_roll_{stat}"]
                checked += 1
                if not _same(_hand_mean(previous_only, stat), file_value):
                    mismatches.append((season, team, entry["match_id"], stat))
                if not _same(_hand_mean(with_own, stat), file_value):
                    would_differ_with_own += 1

    print(f"  team-match x stat values checked: {checked} (870 matches x 2 sides x {len(HAND_STATS)} stats)")
    print(f"  mismatches against the previous-matches-only window: {len(mismatches)}")
    print(f"  values that a window INCLUDING the match itself would have changed: {would_differ_with_own}")
    assert checked == N_MATCHES * 2 * len(HAND_STATS), "FAIL: not every team-match was checked."
    assert not mismatches, f"FAIL: file value != previous-only hand mean for {mismatches[:10]}"
    assert would_differ_with_own > 0, "FAIL: test cannot tell the two windows apart."
    print("  PASS: every roll_ value equals the mean of the team's previous matches only; round 1 is")
    print("  NaN because its window is empty.")


# ---------------------------------------------------------------------------
# No-history drop guard tests (2026-10) -- load_features() drops every
# match with an empty feature instead of imputing it.
# ---------------------------------------------------------------------------

def test_no_nan_in_x() -> None:
    print("\n" + "=" * 90)
    print("TEST 10 -- X has no empty values for A, B and C after load_features")
    print("=" * 90)

    for set_name in FEATURE_SETS:
        X, _, _ = load_features(set_name)
        n_nan = int(X.isna().sum().sum())
        print(f"  set {set_name}: {len(X)} rows x {X.shape[1]} columns, empty values: {n_nan}")
        assert n_nan == 0, f"FAIL: X for set {set_name!r} still has {n_nan} empty value(s)."
    print("  PASS: no empty value left, nothing imputed.")


def test_split_sizes() -> None:
    print("\n" + "=" * 90)
    print("TEST 11 -- final split sizes after the drop, and the always-home-win test accuracy")
    print("=" * 90)

    for set_name in FEATURE_SETS:
        _, y, meta = load_features(set_name)
        train = meta["season"].isin(FINAL_SPLIT["train_seasons"])
        test = meta["season"] == FINAL_SPLIT["test_season"]
        n_train, n_test, test_wins = int(train.sum()), int(test.sum()), int(y[test].sum())
        print(f"  set {set_name}: train {n_train} (expected {N_TRAIN_MATCHES}), "
              f"test {n_test} (expected {N_TEST_MATCHES}), "
              f"always-home-win test accuracy {test_wins}/{n_test} = {test_wins / n_test:.4f} "
              f"(expected {N_TEST_HOME_WINS}/{N_TEST_MATCHES})")
        if EXCLUDE_DRAWS_FROM_TARGET:
            continue
        assert n_train == N_TRAIN_MATCHES, f"FAIL: set {set_name!r} has {n_train} train rows."
        assert n_test == N_TEST_MATCHES, f"FAIL: set {set_name!r} has {n_test} test rows."
        assert test_wins == N_TEST_HOME_WINS, f"FAIL: set {set_name!r} has {test_wins} test home wins."
    print("  PASS: train/test sizes and test home-win share as expected.")


def test_dropped_matches_explained(df: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST 12 -- dropped matches = first-of-season matches (independent date-ordered check)")
    print("            + the DROPPED_MATCH_REASONS exceptions, nothing else")
    print("=" * 90)

    _, _, meta = load_features("A")
    if EXCLUDE_DRAWS_FROM_TARGET:
        df = df[df["result"] != "draw"]
    dropped = set(df["match_id"]) - set(meta["match_id"])
    first = first_of_season_match_ids(df)
    expected = first | set(DROPPED_MATCH_REASONS)

    print(f"  dropped by load_features: {len(dropped)}")
    print(f"  first-of-season (date-ordered check): {len(first)}, "
          f"exceptions: {sorted(DROPPED_MATCH_REASONS)}")
    print(f"  dropped but not expected: {sorted(dropped - expected)}")
    print(f"  expected but not dropped: {sorted(expected - dropped)}")
    assert dropped == expected, "FAIL: dropped set != first-of-season matches + listed exceptions."
    assert not (first & set(DROPPED_MATCH_REASONS)), "FAIL: an exception is also a first-of-season match."
    print("  PASS: every dropped match is explained, every first-of-season match is dropped.")


def test_same_rows_for_all_sets() -> None:
    print("\n" + "=" * 90)
    print("TEST 13 -- A, B and C keep exactly the same matches (B and C add no new empty values)")
    print("=" * 90)

    ids = {name: load_features(name)[2]["match_id"].tolist() for name in FEATURE_SETS}
    print(f"  rows: A {len(ids['A'])}, B {len(ids['B'])}, C {len(ids['C'])}")
    assert ids["A"] == ids["B"] == ids["C"], "FAIL: the sets keep different matches -- results not comparable."
    print("  PASS: identical matches, same order.")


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

    test_no_nan_in_x()
    test_split_sizes()
    test_dropped_matches_explained(source_df)
    test_same_rows_for_all_sets()

    raw_df = load_dataset(INPUT_FOLDER, RAW_INPUT_FILE)
    test_modelling_rows_and_draws(source_df)
    test_target_counts(source_df)
    test_rolling_window_includes_draws(raw_df, source_df)
    test_window_ends_at_previous_match(raw_df, source_df)

    report(source_df)

    save_to_csv(dropped_matches(source_df), DROPPED_FILE, INPUT_FOLDER)
