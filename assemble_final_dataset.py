"""
Final assembly: merge every engineered feature file onto the 870-row
match-stats spine (matches_stats_final.csv) to produce
data/final/top14_complete.csv.

Spine:
    data/processed/matches_stats_final.csv (870 rows) -- the cleaned,
    analysis-ready match table. Left join target for everything else.

Feature files merged in, in this order (all left join on match_id,
spine always on the left):
    data/processed/weather.csv               (870 rows)
    data/processed/travel.csv                (940 rows)
    data/processed/european_congestion.csv   (940 rows)
    data/processed/standings_features.csv    (940 rows)
    data/processed/players_away.csv          (940 rows)

The 940-row feature files cover every match in matches_list.csv,
including the 70 matches_stats_final.csv drops (see
dropped_matches_log.csv) -- the left join on the 870-row spine
naturally discards those extra rows.

A separate, single-column merge (not part of the loop above, since
matches_list.csv also carries season/round/home_team/away_team --
columns already on the running dataframe by this point -- and merging
the whole file would collide on all of them) pulls in just
`is_playoff` from data/processed/matches_list.csv (940 rows,
match_id is unique). validate="one_to_one" enforces that match_id is
also unique on the running-dataframe side at merge time. Verified in
Step 3 that is_playoff==1 marks exactly the 22 round>=27 matches in
the 870-row spine, row for row.

Column collisions: european_congestion.csv, standings_features.csv,
and players_away.csv each carry their own copy of season/round/
home_team/away_team (all three, not just european_congestion.csv --
home_team/away_team aren't in the spine at all, so they get added to
the running dataframe by whichever of these three files is merged
first, then collide again on the other two). Every collision is
verified value-for-value against the running dataframe before being
dropped; any disagreement stops the script rather than silently
picking a side.

Excluded on purpose: venue_overrides.csv,
venue_correction_log.csv, and any *_raw.csv / *_incomplete.csv
/ *_log.csv file.

Read-only on every input. Writes data/final/top14_complete.csv only
if every Step 3 verification passes.

Leakage exclusion: home_bonus_points, away_bonus_points,
home_penalties_scored, and away_penalties_scored are dropped right
after result/score_diff are derived -- keeping them would let a model
decode the outcome instead of predicting it. home_penalties_conceded/
away_penalties_conceded are deliberately KEPT: a discipline indicator,
not a score component.

home_score, away_score, home_tries, and away_tries are KEPT (as of
2026-10) as raw match-level data, not as features of the match they
describe -- src/analysis/build_rolling_features.py uses them only to build
rolling averages over a team's PREVIOUS matches (the same leakage-safe pattern already
used for home_form/away_form). They must never be used as a feature
of the current match itself.
"""

import sys

import pandas as pd

SPINE_PATH = "data/processed/matches_stats_final.csv"
PLAYOFF_SOURCE_PATH = "data/processed/matches_list.csv"
OUTPUT_PATH = "data/final/top14_complete.csv"

LEAKAGE_COLUMNS = [
    "home_bonus_points", "away_bonus_points",
    "home_penalties_scored", "away_penalties_scored",
]

FEATURE_FILES = [
    ("data/processed/weather.csv", "weather.csv"),
    ("data/processed/travel.csv", "travel.csv"),
    ("data/processed/european_congestion.csv", "european_congestion.csv"),
    ("data/processed/standings_features.csv", "standings_features.csv"),
    ("data/processed/players_away.csv", "players_away.csv"),
]

ALWAYS_ZERO_NAN_COLUMNS = [
    "home_has_stakes", "away_has_stakes",
    "home_absence_coefficient", "away_absence_coefficient",
    "home_travel_distance_km", "away_travel_distance_km", "is_neutral_venue",
    "home_euro_congestion", "away_euro_congestion",
    "temperature", "humidity", "precipitation", "rain", "wind_speed",
    "cloud_cover", "is_day",
]


def stop(message):
    """Print the failure and exit with an error, so no output file is written."""
    print(f"\nSTOPPED: {message}", file=sys.stderr)
    sys.exit(1)


def resolve_collisions(running, incoming, incoming_name):
    """
    Find columns (other than match_id) in `incoming` that already exist
    in `running`. Verify their values agree (on the match_ids present in
    both) before dropping them from `incoming` -- a disagreement stops
    the script rather than silently keeping the running dataframe's
    version.
    """
    incoming_cols = [c for c in incoming.columns if c != "match_id"]
    collisions = [c for c in incoming_cols if c in running.columns]

    if not collisions:
        print(f"  no column-name collisions with {incoming_name}")
        return incoming

    check = running[["match_id"] + collisions].merge(
        incoming[["match_id"] + collisions], on="match_id", how="inner",
        suffixes=("_running", "_incoming"),
    )

    mismatches = {}
    for c in collisions:
        mism = check[check[f"{c}_running"] != check[f"{c}_incoming"]]
        if len(mism) > 0:
            mismatches[c] = mism[["match_id", f"{c}_running", f"{c}_incoming"]]

    if mismatches:
        print(f"\nSTOPPED: value disagreement in collision column(s) from {incoming_name}:")
        for c, mism in mismatches.items():
            print(f"  column {c!r} ({len(mism)} mismatching row(s)):")
            print(mism.to_string(index=False))
        sys.exit(1)

    print(f"  collision column(s) from {incoming_name}, values verified identical "
          f"to running dataframe, dropping incoming copy: {collisions}")
    return incoming.drop(columns=collisions)


def assemble_final_dataset():
    """Merge every feature file onto the spine, run the Step 3 checks, write the output if all pass."""
    print("=" * 90)
    print("STEP 1 -- Derive target variables on the spine")
    print("=" * 90)
    spine = pd.read_csv(SPINE_PATH)
    spine["score_diff"] = spine["home_score"] - spine["away_score"]
    spine["result"] = spine["score_diff"].apply(
        lambda d: "home_win" if d > 0 else ("away_win" if d < 0 else "draw")
    )
    print(f"spine rows: {len(spine)}")
    print("result value counts:")
    print(spine["result"].value_counts().to_string())

    missing = [c for c in LEAKAGE_COLUMNS if c not in spine.columns]
    if missing:
        stop(f"leakage column(s) not found in spine, cannot drop: {missing}")
    spine = spine.drop(columns=LEAKAGE_COLUMNS)
    print(f"\nDropped leakage column(s) from spine: {LEAKAGE_COLUMNS}")
    print(f"spine columns after drop: {len(spine.columns)}")

    print("\n" + "=" * 90)
    print("STEP 2 -- Merge feature files")
    print("=" * 90)
    running = spine.copy()

    for path, name in FEATURE_FILES:
        print(f"\n--- merging {name} ---")
        incoming = pd.read_csv(path)

        n_dup = incoming["match_id"].duplicated().sum()
        if n_dup > 0:
            stop(f"{name} has {n_dup} duplicate match_id value(s) -- "
                 f"fix the source file before merging.")

        incoming = resolve_collisions(running, incoming, name)

        before = len(running)
        running = running.merge(incoming, on="match_id", how="left")
        after = len(running)

        print(f"  row count after merge: {after}")
        if after != before:
            stop(f"row count changed after merging {name}: {before} -> {after}. "
                 f"Most likely cause: a duplicate match_id in {name} not caught above, "
                 f"or an unexpected many-to-one relationship.")

        xy_cols = [c for c in running.columns if c.endswith("_x") or c.endswith("_y")]
        if xy_cols:
            stop(f"merge with {name} produced suffixed columns (unresolved collision): {xy_cols}")

    print("\n--- merging is_playoff (matches_list.csv) ---")
    playoff_source = pd.read_csv(PLAYOFF_SOURCE_PATH)[["match_id", "is_playoff"]]

    before = len(running)
    running = running.merge(playoff_source, on="match_id", how="left", validate="one_to_one")
    after = len(running)

    print(f"  row count after merge: {after}")
    if after != before:
        stop(f"row count changed after merging is_playoff: {before} -> {after}.")

    n_missing_playoff = int(running["is_playoff"].isna().sum())
    print(f"  is_playoff NaN count: {n_missing_playoff}")
    if n_missing_playoff > 0:
        bad = running.loc[running["is_playoff"].isna(), ["match_id", "round"]]
        stop(f"{n_missing_playoff} match(es) got no is_playoff value from matches_list.csv "
             f"-- every spine match_id must exist there. Affected match_id/round:\n"
             f"{bad.to_string(index=False)}")

    print("\n" + "=" * 90)
    print("STEP 3 -- Verification")
    print("=" * 90)

    print("\n(a) final row count")
    print(f"  {len(running)} (expected 870)")
    if len(running) != 870:
        stop(f"final row count is {len(running)}, expected 870.")

    print("\n(b) no _x/_y suffixed columns")
    xy_cols = [c for c in running.columns if c.endswith("_x") or c.endswith("_y")]
    print(f"  found: {xy_cols}")
    if xy_cols:
        stop(f"suffixed columns present: {xy_cols}")

    print("\n(c) NaN audit")
    n_round1 = int((spine["round"] == 1).sum())
    n_round30 = int((spine["round"] == 30).sum())
    print(f"  n_round1 (from spine) = {n_round1}")
    print(f"  n_round30 (from spine) = {n_round30}")

    expected_nan = {
        "home_form": n_round1 + n_round30,
        "away_form": n_round1 + n_round30,
        "home_position": n_round30,
        "away_position": n_round30,
    }
    for col, expected in expected_nan.items():
        actual = int(running[col].isna().sum())
        print(f"  {col}: expected NaN = {expected}, actual = {actual}")
        if actual != expected:
            bad = running.loc[running[col].isna(), ["match_id", "round"]]
            stop(f"{col} NaN count mismatch (expected {expected}, got {actual}). "
                 f"Affected match_id/round:\n{bad.to_string(index=False)}")

    for col in ALWAYS_ZERO_NAN_COLUMNS:
        actual = int(running[col].isna().sum())
        print(f"  {col}: expected NaN = 0, actual = {actual}")
        if actual != 0:
            bad = running.loc[running[col].isna(), ["match_id", "round"]]
            stop(f"{col} has {actual} unexpected NaN(s). Affected match_id/round:\n"
                 f"{bad.to_string(index=False)}")

    # Any other column with unexpected NaNs at all (outside the ones just checked
    # and outside the spine's own known-NaN raw stat columns) would also be a red
    # flag -- but the spine's raw match-stat NaNs (if any) aren't in scope here
    # since Step 3 only asks about the merged-in feature columns.

    print("\n(c2) is_playoff vs round>=27 agreement")
    mismatch = running[(running["is_playoff"] == 1) != (running["round"] >= 27)]
    print(f"  is_playoff==1 count: {int((running['is_playoff'] == 1).sum())}")
    print(f"  round>=27 count:     {int((running['round'] >= 27).sum())}")
    print(f"  mismatching rows: {len(mismatch)}")
    if len(mismatch) > 0:
        stop(f"is_playoff disagrees with round>=27 on {len(mismatch)} row(s):\n"
             f"{mismatch[['match_id', 'round', 'is_playoff']].to_string(index=False)}")

    print("\n(d) final column list")
    print(f"  total columns: {len(running.columns)}")
    for c in running.columns:
        print(f"    {c}")

    print("\n(e) spot checks")
    round1_match = running[running["round"] == 1].iloc[0]
    round30_match = running[running["round"] == 30].iloc[0]
    big_absence_candidates = running[
        (running["home_absence_coefficient"] > 0.3) | (running["away_absence_coefficient"] > 0.3)
    ]
    if len(big_absence_candidates) == 0:
        stop("no match found with home_absence_coefficient or away_absence_coefficient > 0.3 "
             "-- cannot complete the required spot-check.")
    absence_match = big_absence_candidates.iloc[0]

    for label, row in [("round-1 match", round1_match),
                        ("round-30 match", round30_match),
                        ("high-absence match (>0.3)", absence_match)]:
        print(f"\n  --- {label}: match_id {row['match_id']} ---")
        for c in running.columns:
            print(f"    {c}: {row[c]!r}")

    print("\n(f) result distribution / score_diff sanity")
    print(running["result"].value_counts().to_string())
    print(f"  score_diff min={running['score_diff'].min()}, "
          f"max={running['score_diff'].max()}, mean={running['score_diff'].mean():.2f}")
    if running["score_diff"].abs().max() > 100:
        print("  WARNING: score_diff magnitude exceeds 100 -- implausible for a rugby "
              "match, investigate before trusting this dataset.")

    print("\n(g) raw tries/score sanity")
    tries_diff = running["home_tries"] - running["away_tries"]
    corr = tries_diff.corr(running["score_diff"])
    print(f"  correlation(home_tries - away_tries, score_diff) = {corr:.4f}")

    score_diff_matches = (running["score_diff"] == running["home_score"] - running["away_score"]).all()
    print(f"  score_diff == home_score - away_score on all rows: {score_diff_matches}")
    if not score_diff_matches:
        stop("score_diff does not equal home_score - away_score on every row.")

    print("\n" + "=" * 90)
    print("All Step 3 checks passed.")
    print("=" * 90)

    import os
    os.makedirs("data/final", exist_ok=True)
    running.to_csv(OUTPUT_PATH, index=False)
    print(f"\nWrote {len(running)} rows, {len(running.columns)} columns to {OUTPUT_PATH}")


if __name__ == "__main__":
    assemble_final_dataset()
