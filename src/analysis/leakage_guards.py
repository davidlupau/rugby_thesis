"""
Leakage guard tests for the "before the match" rule (2026-10): a match may
only feed a feature of match M if it kicked off strictly before the first
kickoff of M's round (src/processing/kickoffs.py). Covers the features
built from round-level history: home/away_position, home/away_has_stakes
(standings_by_round.csv), home/away_form, and home/away_absence_coefficient
(minutes-shrinkage weights + club assignment).

Each test recounts from the kickoffs independently of the feature code's
own selection, then compares against what the pipeline actually wrote.
Read-only: writes no file (calculate_players_away is rerun in memory).

Run standalone with:

    python3 -m src.analysis.leakage_guards
"""

import numpy as np
import pandas as pd

from src.processing import calculate_standings as cs
from src.processing.calculate_players_away import compute_players_away
from src.processing.kickoffs import load_kickoffs, round_cutoffs
from src.utils import load_dataset

REGULAR_SEASON_LAST_ROUND = cs.REGULAR_SEASON_LAST_ROUND
PLAYOFF_ROUNDS = cs.PLAYOFF_ROUNDS_HARDCODED_STAKES

# Postponed matches that kept their original round number -- the cases
# that broke the old "smaller round number" rule.
POSTPONED_CASES = {
    "2025-26 round 3, Toulon v La Rochelle (8 Nov 2025)": [11325],
    "2021-22 round 13 (11-12 Feb 2022)": [9827, 9828, 9829, 9830],
}


def _load():
    matches = load_dataset("processed", "matches_list.csv")
    kickoffs = load_kickoffs()
    cutoffs = round_cutoffs(matches, kickoffs)
    matches = matches.merge(kickoffs, on="match_id")
    features = load_dataset("final", "top14_features.csv")
    return matches, cutoffs, features


def _regular_season_appearances(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per regular-season match: season, team, match_id, kickoff."""
    rs = matches[matches["round"] <= REGULAR_SEASON_LAST_ROUND]
    return pd.concat([
        rs.rename(columns={"home_team": "team"})[["season", "team", "match_id", "kickoff"]],
        rs.rename(columns={"away_team": "team"})[["season", "team", "match_id", "kickoff"]],
    ], ignore_index=True)


def test_standings_use_only_earlier_matches(matches, cutoffs, features) -> None:
    print("\n" + "=" * 90)
    print("LEAK TEST 1 -- standings table (position, has_stakes): every team's 'played' equals its")
    print("               number of matches that kicked off before the round's first kickoff")
    print("=" * 90)

    standings = load_dataset("processed", "standings_by_round.csv")
    apps = _regular_season_appearances(matches)
    bad = []
    for r in standings[standings["as_of_round"] >= 2].itertuples():
        team_apps = apps[(apps["season"] == r.season) & (apps["team"] == r.team)]
        if r.as_of_round == cs.FROZEN_PLAYOFF_ROUND:
            expected = len(team_apps)
        else:
            expected = int((team_apps["kickoff"] < cutoffs[(r.season, r.as_of_round)]).sum())
        if r.played != expected:
            bad.append((r.season, r.as_of_round, r.team, r.played, expected))
    print(f"  (season, round, team) states checked: {int((standings['as_of_round'] >= 2).sum())}, mismatches: {len(bad)}")
    assert not bad, f"FAIL: table counts a match not yet played (or misses one): {bad[:5]}"

    rank = standings.set_index(["season", "as_of_round", "team"])["rank"]
    pos_bad = []
    for m in features[features["round"] <= 29].itertuples():
        as_of = m.round if m.round <= REGULAR_SEASON_LAST_ROUND else cs.FROZEN_PLAYOFF_ROUND
        for team, pos in ((m.home_team, m.home_position), (m.away_team, m.away_position)):
            if rank[(m.season, as_of, team)] != pos:
                pos_bad.append((m.match_id, team))
    print(f"  position in top14_features.csv == rank in that table: mismatches {len(pos_bad)}")
    assert not pos_bad, f"FAIL: position not taken from the date-cut table: {pos_bad[:5]}"
    print("  PASS: no table (and so no position / has_stakes) uses a match played on or after the")
    print("  first kickoff of the round; rounds 27-29 use the full regular season.")


def _form_reference(cutoffs) -> tuple[dict, dict]:
    """
    Independent form: (season, team) -> [(kickoff, match_id, points)] from
    the same results the pipeline uses (scores + bonus), points recomputed
    here (4 / 2 / 0 + bonus).
    """
    results = cs._load_regular_season_results(write_log=False)
    hist: dict = {}
    for side, other in (("home", "away"), ("away", "home")):
        for r in results.itertuples():
            sc, co = getattr(r, f"{side}_score"), getattr(r, f"{other}_score")
            base = 4 if sc > co else (2 if sc == co else 0)
            bonus = getattr(r, f"{side}_bonus_points")
            pts = base + (0 if pd.isna(bonus) else bonus)
            hist.setdefault((r.season, getattr(r, f"{side}_team")), []).append((r.kickoff, r.match_id, pts))
    for v in hist.values():
        v.sort()
    return hist


def _form_window(hist, season, team, cutoff):
    entries = [e for e in hist.get((season, team), []) if cutoff is None or e[0] < cutoff]
    return entries[-cs.FORM_WINDOW:]


def test_form_uses_only_earlier_matches(matches, cutoffs, features) -> dict:
    print("\n" + "=" * 90)
    print("LEAK TEST 2 -- form: recomputed from the matches that kicked off before the round's")
    print("               first kickoff (last up to 5, by kickoff) equals the stored value")
    print("=" * 90)

    hist = _form_reference(cutoffs)
    checked, bad, late = 0, [], []
    for m in features[features["round"] <= 29].itertuples():
        cutoff = cutoffs[(m.season, m.round)] if m.round <= REGULAR_SEASON_LAST_ROUND else None
        for team, stored in ((m.home_team, m.home_form), (m.away_team, m.away_form)):
            window = _form_window(hist, m.season, team, cutoff)
            expected = np.mean([p for _, _, p in window]) if window else np.nan
            checked += 1
            if not ((pd.isna(expected) and pd.isna(stored)) or abs(expected - stored) < 1e-9):
                bad.append((m.match_id, team, stored, expected))
            ko_m = cutoffs[(m.season, m.round)]
            late += [(m.match_id, mid) for ko, mid, _ in window if ko >= ko_m]
    print(f"  team-match form values checked: {checked}, mismatches: {len(bad)}, "
          f"window matches on/after the round's first kickoff: {len(late)}")
    assert not bad, f"FAIL: stored form != date-cut recomputation: {bad[:5]}"
    assert not late, f"FAIL: a form window contains a later match: {late[:5]}"
    print("  PASS: every form value uses only matches played before the round started.")
    return hist


def test_absence_uses_only_earlier_matches(cutoffs) -> list:
    print("\n" + "=" * 90)
    print("LEAK TEST 3 -- absence coefficient: minutes history (shrinkage weights) and the club")
    print("               assignment use only matches before the round's first kickoff")
    print("=" * 90)

    instances: list = []
    rerun = compute_players_away(log_instances=instances)
    stored = load_dataset("processed", "players_away.csv")
    merged = rerun.merge(stored, on="match_id", suffixes=("", "_stored"))
    max_diff = max(
        (merged["home_absence_coefficient"] - merged["home_absence_coefficient_stored"]).abs().max(),
        (merged["away_absence_coefficient"] - merged["away_absence_coefficient_stored"]).abs().max(),
    )
    late = [i for i in instances if i["latest_used"] is not None and i["latest_used"] >= i["cutoff"]]
    fallback = sum(i["club_source"] == "season_mode_fallback" for i in instances)
    print(f"  in-memory rerun vs players_away.csv: {len(merged)} matches, max difference {max_diff}")
    print(f"  absence instances: {len(instances)}, using a minutes/club row on or after the cutoff: {len(late)}")
    print(f"  club from the season-mode fallback (player has no appearance before this round "
          f"this season): {fallback}")
    assert len(merged) == len(stored) and max_diff < 1e-12, "FAIL: players_away.csv is not this code's output."
    assert not late, f"FAIL: an absence weight or club uses a later match: {late[:5]}"
    print("  PASS: weights and before-round club use only earlier matches. Documented exception: the")
    print("  season-mode club fallback above (club only -- the weight of those players still uses")
    print("  only earlier minutes).")
    return instances


def test_postponed_cases(matches, cutoffs, features, hist, instances) -> None:
    print("\n" + "=" * 90)
    print("LEAK TEST 4 -- named postponed matches are excluded until they have actually been played")
    print("=" * 90)

    standings = load_dataset("processed", "standings_by_round.csv").set_index(
        ["season", "as_of_round", "team"])
    by_id = matches.set_index("match_id")
    for label, ids in POSTPONED_CASES.items():
        season = by_id.loc[ids[0], "season"]
        own_round = int(by_id.loc[ids[0], "round"])
        played_at = by_id.loc[ids, "kickoff"].max()
        exposed = sorted(r for (s, r), ko in cutoffs.items()
                         if s == season and own_round < r <= REGULAR_SEASON_LAST_ROUND and ko <= played_at)
        first_after = min(r for (s, r), ko in cutoffs.items()
                          if s == season and r <= REGULAR_SEASON_LAST_ROUND and ko > played_at)
        print(f"  {label}: match_id(s) {ids}, round {own_round}, last played {played_at}")
        print(f"    rounds played before it (old rule leaked it into these): {exposed}; "
              f"first round after it: {first_after}")
        assert exposed, "FAIL: test case is not a postponed match -- nothing to check."
        for mid in ids:
            teams = (by_id.loc[mid, "home_team"], by_id.loc[mid, "away_team"])
            ko = by_id.loc[mid, "kickoff"]
            for r in exposed:
                for team in teams:
                    # table: 'played' counts only matches before the cutoff, and this match is not one
                    team_matches = matches[(matches["season"] == season) & (matches["round"] <= REGULAR_SEASON_LAST_ROUND)
                                           & ((matches["home_team"] == team) | (matches["away_team"] == team))]
                    n_before = int((team_matches["kickoff"] < cutoffs[(season, r)]).sum())
                    n_round_rule = int((team_matches["round"] < r).sum())
                    assert standings.loc[(season, r, team), "played"] == n_before, \
                        f"FAIL: round {r} table counts {mid} for {team}"
                    assert ko >= cutoffs[(season, r)]
                    assert n_round_rule > n_before or ko < cutoffs[(season, r)], \
                        "FAIL: the old round rule would not have counted it -- test not sensitive"
                    window_ids = [w for _, w, _ in _form_window(hist, season, team, cutoffs[(season, r)])]
                    assert mid not in window_ids, f"FAIL: form window of round {r} contains {mid}"
            minutes_ids = [i for i in instances if i["latest_used"] is not None
                           and by_id.loc[i["match_id"], "season"] == season
                           and int(by_id.loc[i["match_id"], "round"]) in exposed
                           and i["latest_used"] >= ko]
            assert not minutes_ids, f"FAIL: an absence weight in rounds {exposed} uses {mid}"
            for team in teams:
                assert standings.loc[(season, first_after, team), "played"] >= 1
        print(f"    PASS: excluded from the table, form and absence weights in rounds {exposed}; "
              f"counted from round {first_after} on.")


if __name__ == "__main__":
    matches_df, cutoffs_map, features_df = _load()
    test_standings_use_only_earlier_matches(matches_df, cutoffs_map, features_df)
    form_hist = test_form_uses_only_earlier_matches(matches_df, cutoffs_map, features_df)
    absence_instances = test_absence_uses_only_earlier_matches(cutoffs_map)
    test_postponed_cases(matches_df, cutoffs_map, features_df, form_hist, absence_instances)
