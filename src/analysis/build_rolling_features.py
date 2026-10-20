"""
Build data/final/top14_features.csv: rolling-average features for each
team, derived strictly from its own PREVIOUS matches -- never the match
being predicted.

Context: top14_complete.csv's raw per-match columns (home_score, away_score,
home_tries, away_tries, and every LNR match-statistic column) describe the
match itself and must never be used as a feature of that same match. This
module exists to turn them into something that CAN be used: for every
match, each team's average of its own last ROLLING_WINDOW (src/constants.py,
currently 5) matches, computed strictly before this one.

Read-only on data/final/top14_complete.csv. Writes
data/final/top14_features.csv only -- top14_complete.csv is never modified.

Not wired into main.py: that file imports a module (`data_processing`)
that no longer exists anywhere in src/ and cannot currently run at all.
It predates the src/processing/ pipeline architecture and is dead code,
not the project's real entry point (see README.md -- that's
build_dataset.py / assemble_final_dataset.py). Left untouched on purpose
(2026-10 conversation) -- it will be rewritten when the ML/training phase
starts. Run this module standalone with:

    python3 -m src.analysis.build_rolling_features

STEP 1 -- window rule
---------------------------------------------------------------------------
Same shape as home_form/away_form in calculate_standings.py, but a
DIFFERENT, unshared constant (ROLLING_WINDOW, not FORM_WINDOW -- the two
are intentionally not refactored into one). Last up to ROLLING_WINDOW
matches, strictly before this one, same season only (form never bridges
seasons either -- squad turnover between Top 14 seasons is substantial).
Round 1 = NaN (no prior match to average, not an imputed proxy). Rounds 2
through ROLLING_WINDOW = a partial window of whatever matches have
actually been played (NOT NaN -- see STEP 3's min_periods=1). Round
ROLLING_WINDOW+1 onward = a full window of ROLLING_WINDOW matches.

STEP 2 -- ordering: BY MATCH_DATE, NOT BY ROUND NUMBER
---------------------------------------------------------------------------
Form (calculate_standings.py) also orders by kickoff since 2026-10, but
cuts at the round's FIRST kickoff (one history per round); the roll_
features here cut at each match's own date. top14_complete.csv's
match_date is fully populated (0 missing across all 870 rows, confirmed
2026-10), so date ordering is the more correct notion of "previous
matches", since a round LABEL can be out of chronological order when a
match is rescheduled.

CONFIRMED CONSEQUENCE (2026-10): 14 (season, team) combinations have at
least one rescheduled match where date-order and round-number-order
disagree -- e.g. 2021-2022 ASM Clermont played its round-16 match
(2022-01-30) before its round-13 match (2022-02-12); 2024-2025 ASM
Clermont's nominal "round 23" match (match_id 11306) was actually played
2025-05-24, after its round-24 match (2025-05-17). For these teams, "last
5 matches" by date genuinely differs from "last 5 matches" by round
label. Treated as correct, not a bug -- it reflects what actually
happened, which is what a rolling-form feature should track.

STEP 3 -- method
---------------------------------------------------------------------------
Reshape to one row per team per match ("appearances": every match
contributes a home-side row and an away-side row), sorted within each
(season, team) group by match_date then match_id (tie-break). Every
roll_ column is built with:

    df.groupby(["season", "team"])[col].transform(
        lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
    )

NOT groupby(...).rolling(...).mean().shift(1). Confirmed by testing
(2026-10): calling .shift(1) AFTER groupby().rolling() shifts across
group boundaries -- the first row of a team's new season received the
previous season's last rolling value. transform(), with the shift done
INSIDE the lambda before the rolling call, keeps every step within its
own (season, team) group and preserves the original row order.

min_periods=1 is also what makes the 4 rate columns (STEP 5) skip, rather
than propagate, a single 0-denominator NaN: confirmed by testing that
rolling(5, min_periods=1).mean() treats an internal NaN as missing data
(it averages whatever non-NaN values remain in the window) -- only the
stricter default min_periods (= window size) makes one NaN poison the
next ROLLING_WINDOW-1 results. No custom nanmean code needed.

STEP 4 -- plain-average stats (team's own value in that match, PLAIN_AVERAGE_STATS)
STEP 5 -- rate stats (per-match rate first, THEN rolled; 0-denominator -> NaN)
STEP 6 -- built from result/score_diff: margin (points for minus against,
          this team's perspective), win_rate (1 = this team won, 0 for a
          draw or a loss)
---------------------------------------------------------------------------
See the column lists below. Output: 870 rows (left merge onto
top14_complete.csv, row count never changes), 25 source columns x 2 sides
= 50 new home_roll_*/away_roll_* columns.
"""

import numpy as np
import pandas as pd

from src.constants import ROLLING_WINDOW
from src.utils import load_dataset, save_to_csv

INPUT_FOLDER = "final"
INPUT_FILE = "top14_complete.csv"
OUTPUT_FOLDER = "final"
OUTPUT_FILE = "top14_features.csv"

# Team's own raw value in that match, averaged as-is.
PLAIN_AVERAGE_STATS = [
    "territory", "possession_own_half", "possession_opponent_half",
    "possession_opponent_22", "lineouts_opponents_won", "knockons",
    "penalties_conceded", "yellow_cards", "red_cards", "tackles_made",
    "tackles_off_made", "kicks", "passes", "line_breaks", "offloads",
    "turnovers", "tries",
]

# Extra raw columns needed only to compute the rate stats (STEP 5) --
# not averaged directly themselves.
RATE_INPUT_ONLY_STATS = [
    "scrums_played", "scrums_won", "scrums_reset",
    "lineouts_played", "lineouts_own_won", "tackles_missed",
]

# Every home_<x>/away_<x> column pulled into the per-team "appearances"
# table, team's own side only.
TEAM_OWN_COLUMNS = PLAIN_AVERAGE_STATS + RATE_INPUT_ONLY_STATS

# Source column (on `appearances`) -> output roll_ column name.
ROLL_SOURCE_TO_OUTPUT = {c: f"roll_{c}" for c in PLAIN_AVERAGE_STATS}
ROLL_SOURCE_TO_OUTPUT.update({
    "points_scored": "roll_points_scored",
    "points_conceded": "roll_points_conceded",
    "scrum_win_rate": "roll_scrum_win_rate",
    "scrum_reset_rate": "roll_scrum_reset_rate",
    "lineout_win_rate": "roll_lineout_win_rate",
    "tackle_success_rate": "roll_tackle_success_rate",
    "margin": "roll_margin",
    "win": "roll_win_rate",
})
RATE_SOURCE_COLS = ["scrum_win_rate", "scrum_reset_rate", "lineout_win_rate", "tackle_success_rate"]


def _safe_rate(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """numerator / denominator, NaN wherever denominator is 0 (no imputation)."""
    return numerator / denominator.replace(0, np.nan)


def _build_appearances(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per team per match: every match in df contributes a "home" row
    and an "away" row, each carrying that team's own stats (TEAM_OWN_COLUMNS),
    its opponent's identity, and its own points scored/conceded (needs the
    OTHER side's score column, not a direct rename). match_date is parsed
    to datetime here for the sort in _add_rolling_columns.
    """
    base_cols = ["match_id", "season", "round", "match_date", "result"]

    home_rename = {f"home_{c}": c for c in TEAM_OWN_COLUMNS}
    away_rename = {f"away_{c}": c for c in TEAM_OWN_COLUMNS}

    home = df[base_cols + list(home_rename.keys()) +
              ["home_team", "away_team", "home_score", "away_score"]].copy()
    home = home.rename(columns=home_rename)
    home = home.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "home_score": "points_scored", "away_score": "points_conceded",
    })
    home["side"] = "home"
    home["win"] = (home["result"] == "home_win").astype(int)

    away = df[base_cols + list(away_rename.keys()) +
              ["home_team", "away_team", "home_score", "away_score"]].copy()
    away = away.rename(columns=away_rename)
    away = away.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "away_score": "points_scored", "home_score": "points_conceded",
    })
    away["side"] = "away"
    away["win"] = (away["result"] == "away_win").astype(int)

    appearances = pd.concat([home, away], ignore_index=True)
    appearances["match_date"] = pd.to_datetime(appearances["match_date"])
    appearances["margin"] = appearances["points_scored"] - appearances["points_conceded"]

    # STEP 5 -- per-match rates, before any rolling.
    appearances["scrum_win_rate"] = _safe_rate(appearances["scrums_won"], appearances["scrums_played"])
    appearances["scrum_reset_rate"] = _safe_rate(appearances["scrums_reset"], appearances["scrums_played"])
    appearances["lineout_win_rate"] = _safe_rate(appearances["lineouts_own_won"], appearances["lineouts_played"])
    appearances["tackle_success_rate"] = _safe_rate(
        appearances["tackles_made"], appearances["tackles_made"] + appearances["tackles_missed"]
    )

    return appearances


def _add_rolling_columns(appearances: pd.DataFrame) -> pd.DataFrame:
    """
    Sort each (season, team) group by match_date (tie: match_id), then add
    every roll_ column via groupby(...).transform(shift-then-rolling) --
    see STEP 3 in the module docstring for why transform(), not
    groupby().rolling().shift().
    """
    appearances = appearances.sort_values(
        ["season", "team", "match_date", "match_id"]
    ).reset_index(drop=True)

    grouped = appearances.groupby(["season", "team"])
    for source_col, out_col in ROLL_SOURCE_TO_OUTPUT.items():
        appearances[out_col] = grouped[source_col].transform(
            lambda s: s.shift(1).rolling(ROLLING_WINDOW, min_periods=1).mean()
        )

    return appearances


def build_rolling_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (result, appearances): `result` is top14_complete.csv with the
    50 new home_roll_*/away_roll_* columns merged on; `appearances` is the
    long-format (team, match) table the rolling columns were computed on
    (kept for testing/reporting -- see the bottom of this file).
    """
    appearances = _build_appearances(df)
    appearances = _add_rolling_columns(appearances)

    roll_cols = list(ROLL_SOURCE_TO_OUTPUT.values())

    home_roll = appearances.loc[appearances["side"] == "home", ["match_id"] + roll_cols]
    home_roll = home_roll.rename(columns={c: f"home_{c}" for c in roll_cols})

    away_roll = appearances.loc[appearances["side"] == "away", ["match_id"] + roll_cols]
    away_roll = away_roll.rename(columns={c: f"away_{c}" for c in roll_cols})

    result = df.merge(home_roll, on="match_id", how="left", validate="one_to_one")
    result = result.merge(away_roll, on="match_id", how="left", validate="one_to_one")

    if len(result) != len(df):
        raise RuntimeError(f"row count changed during rolling-feature merge: {len(df)} -> {len(result)}")

    return result, appearances


# ---------------------------------------------------------------------------
# Tests (item 7) -- run from __main__ below, printed, not silent.
# ---------------------------------------------------------------------------

def test_leakage(df: pd.DataFrame, original_appearances: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST (a) -- leakage")
    print("=" * 90)

    candidate = df[(df["season"] == "2021-2022") & (df["round"] == 6)].iloc[0]
    target_match_id, target_team = candidate["match_id"], candidate["home_team"]
    print(f"  perturbing match_id {target_match_id} ({target_team}'s home_tackles_made, "
          f"round {candidate['round']}, {candidate['season']}, +999)")

    df2 = df.copy()
    df2.loc[df2["match_id"] == target_match_id, "home_tackles_made"] += 999
    _, perturbed_appearances = build_rolling_features(df2)

    def _own_value(app, mid, team):
        return app.loc[(app["match_id"] == mid) & (app["team"] == team), "roll_tackles_made"].iloc[0]

    before = _own_value(original_appearances, target_match_id, target_team)
    after = _own_value(perturbed_appearances, target_match_id, target_team)
    print(f"  {target_team}'s OWN roll_tackles_made for match {target_match_id}: before={before}, after={after}")
    assert before == after or (pd.isna(before) and pd.isna(after)), \
        "FAIL: perturbing a match's own stat changed its own roll_ value -- leakage."
    print("  PASS: the match's own roll_ value is unchanged.")

    team_hist = original_appearances[
        (original_appearances["season"] == candidate["season"]) & (original_appearances["team"] == target_team)
    ].sort_values(["match_date", "match_id"])
    later = team_hist[team_hist["match_date"] > candidate["match_date"]].head(ROLLING_WINDOW - 1)

    changed = []
    for mid in later["match_id"]:
        b = _own_value(original_appearances, mid, target_team)
        a = _own_value(perturbed_appearances, mid, target_team)
        same = (b == a) or (pd.isna(b) and pd.isna(a))
        print(f"    later match_id {mid}: before={b}, after={a}{'  (unchanged)' if same else '  (CHANGED)'}")
        if not same:
            changed.append(mid)
    assert len(changed) > 0, "FAIL: the perturbation never propagated to any later match."
    print(f"  PASS: {len(changed)}/{len(later)} subsequent match(es) for {target_team} changed, as expected.")


def test_first_appearance_nan(appearances: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST (a2) -- every team's first appearance of every season must be fully NaN")
    print("=" * 90)

    roll_cols = list(ROLL_SOURCE_TO_OUTPUT.values())
    ordered = appearances.sort_values(["season", "team", "match_date", "match_id"])
    # NOTE: GroupBy.first() is the wrong tool here -- it returns the first
    # NON-NULL value per COLUMN independently, not the literal first row,
    # which would silently pull a later row's non-NaN roll_ value into
    # what looks like "the first appearance". head(1) takes the literal
    # first row of each group instead (confirmed by testing, 2026-10).
    first_rows = ordered.groupby(["season", "team"], as_index=False).head(1)

    bad_mask = first_rows[roll_cols].notna().any(axis=1)
    n_bad = int(bad_mask.sum())
    print(f"  (season, team) combinations checked: {len(first_rows)}")
    print(f"  combinations whose first appearance has a non-NaN roll_ value: {n_bad}")
    if n_bad:
        print(first_rows.loc[bad_mask, ["season", "team"]].to_string(index=False))
    assert n_bad == 0, "FAIL: a team's first appearance of a season has a non-NaN roll_ value."
    print("  PASS: every first appearance is fully NaN across all 25 roll_ columns.")


def test_nan_pattern(appearances: pd.DataFrame) -> None:
    print("\n" + "=" * 90)
    print("TEST (b) -- NaN pattern by round")
    print("=" * 90)
    print("  Note: rounds 2-5 are a PARTIAL window (fewer than 5 prior matches), not NaN --")
    print("  min_periods=1 means a partial window still produces a value. Only round 1 (no")
    print("  prior match at all) is NaN for the plain-average/margin/win_rate columns. The")
    print("  4 rate columns can ALSO be NaN past round 5, wherever a 0-denominator match")
    print("  (see STEP 5) is still inside the lookback window.")

    plain_cols = [ROLL_SOURCE_TO_OUTPUT[c] for c in PLAIN_AVERAGE_STATS +
                  ["points_scored", "points_conceded", "margin", "win"]]
    rate_cols = [ROLL_SOURCE_TO_OUTPUT[c] for c in RATE_SOURCE_COLS]

    def _summarise(g):
        return pd.Series({
            "n_appearances": len(g),
            "plain_any_nan": int(g[plain_cols].isna().any(axis=1).sum()),
            "rate_any_nan": int(g[rate_cols].isna().any(axis=1).sum()),
        })

    summary = appearances.groupby("round", group_keys=True).apply(_summarise, include_groups=False)
    print(summary.to_string())


def hand_check(appearances: pd.DataFrame, team: str = "Stade Toulousain",
                season: str = "2021-2022", stat: str = "tries") -> None:
    print("\n" + "=" * 90)
    print(f"TEST (c) -- hand check: {team}, {season}, stat='{stat}'")
    print("=" * 90)

    out_col = ROLL_SOURCE_TO_OUTPUT[stat]
    hist = appearances[
        (appearances["season"] == season) & (appearances["team"] == team)
    ].sort_values(["match_date", "match_id"]).reset_index(drop=True)

    print(hist[["match_id", "round", "match_date", stat, out_col]].to_string(index=False))

    pos = 6  # 7th appearance (0-indexed 6) -- guarantees a full 5-match prior window
    pick = hist.iloc[pos]
    prior5 = hist.iloc[pos - ROLLING_WINDOW:pos][stat]
    manual_mean = prior5.mean()

    print(f"\n  Hand check on match_id {pick['match_id']} "
          f"(round {pick['round']}, {pick['match_date'].date()}):")
    print(f"    prior {ROLLING_WINDOW} raw '{stat}' values (by date order): {prior5.tolist()}")
    print(f"    manual mean: {manual_mean}")
    print(f"    {out_col} column value: {pick[out_col]}")
    assert abs(manual_mean - pick[out_col]) < 1e-9, \
        "FAIL: hand-computed mean disagrees with the roll_ column."
    print("  PASS: hand-computed mean matches the roll_ column exactly.")


def report_2022_23_gap(appearances: pd.DataFrame) -> None:
    """
    Item 8 -- report only, do not fix. See the module docstring's STEP 1/2
    and the 2026-10 conversation: calculate_standings.py patches the
    2022-23 rounds 10-18 gap internally (regular_season_stats.csv
    fallback), so home_form/home_position see a continuous round-by-round
    history straight through it. top14_complete.csv has no such patch --
    those same matches were never in the 870-row spine to begin with --
    so the roll_ features built here skip over the gap entirely.
    """
    print("\n" + "=" * 90)
    print("REPORT (item 8) -- 2022-23 rounds 10-18 gap: roll_ window vs. form (report only)")
    print("=" * 90)

    gap_season = "2022-2023"
    hist_by_team = {
        team: grp.sort_values(["match_date", "match_id"]).reset_index(drop=True)
        for team, grp in appearances[appearances["season"] == gap_season].groupby("team")
    }

    print(f"  For every team, the window its FIRST post-gap match (round 19) actually draws on:\n")
    for team, hist in sorted(hist_by_team.items()):
        resume_idx = hist.index[hist["round"] == 19]
        if len(resume_idx) == 0:
            continue
        pos = resume_idx[0]
        window = hist.iloc[max(0, pos - ROLLING_WINDOW):pos]
        rounds_in_window = window["round"].tolist()
        print(f"    {team:28s} round19 (match_id {hist.loc[pos, 'match_id']}): "
              f"window = rounds {rounds_in_window}")

    print(f"\n  Every window above reaches back to round 9 or 10 and earlier -- rounds 11-18 (and 4 of")
    print(f"  round 10's 7 matches) are entirely absent from this team's history, not skipped-and-noted,")
    print(f"  just absent, because those 60 matches (56 in rounds 11-18 + 4 in round 10) were never in")
    print(f"  the 870-row spine top14_complete.csv is built from.")
    print(f"  calculate_standings.py's home_form/home_position, by contrast, read a DIFFERENT,")
    print(f"  fallback-patched source (regular_season_stats.csv) for exactly these 60 matches, so")
    print(f"  form's 'last 5' at round 19 is rounds 14-18 -- a real 5-round lookback, not a ~9-10")
    print(f"  round one. This is a genuine asymmetry between the two features at this gap, left")
    print(f"  as-is per instruction (report only, do not fix).")


if __name__ == "__main__":
    source_df = load_dataset(INPUT_FOLDER, INPUT_FILE)

    final_result, final_appearances = build_rolling_features(source_df)

    print("=" * 90)
    print(f"Wrote {len(final_result)} rows, {len(final_result.columns)} columns "
          f"(expected 870, 130) to data/{OUTPUT_FOLDER}/{OUTPUT_FILE}")
    print("=" * 90)
    save_to_csv(final_result, OUTPUT_FILE, OUTPUT_FOLDER)

    test_leakage(source_df, final_appearances)
    test_first_appearance_nan(final_appearances)
    test_nan_pattern(final_appearances)
    hand_check(final_appearances)
    report_2022_23_gap(final_appearances)
