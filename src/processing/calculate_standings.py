"""
Build the round-by-round Top 14 standings table and three derived,
leakage-safe match-level features: form, league position, and stakes.

Sources:
    data/processed/matches_stats_final.csv
        Cleaned match results (season, round, home_score, away_score,
        home_bonus_points, away_bonus_points), keyed by match_id.
        home_team/away_team are NOT in this file -- joined in from
        matches_list.csv below.
    data/processed/matches_list.csv
        match_id -> season, round, home_team, away_team. Also the
        authoritative list of "which 14 teams are in Top 14 this season"
        (promotion/relegation means this set changes season to season).
    data/processed/regular_season_stats.csv
        The raw, pre-cleaning scrape output matches_stats_final.csv is
        itself built from (see clean_dataset.py's build_merged_matches() /
        drop_bad_rows()). Used ONLY as a fallback for round<=26 matches
        that drop_bad_rows() removed from matches_stats_final.csv --
        confirmed a genuine pipeline output (scraped in scrape_lnr.py,
        retried in retry_scraping.py, merged/cleaned in clean_dataset.py),
        not a hand-assembled or stale file.

STEP 0 -- regular-season cutoff (confirmed against the data, not assumed)
--------------------------------------------------------------------------
round <= 26 cleanly isolates the regular season in every one of the 5
seasons -- no exceptions. Rounds 27-30 are, per playoffs.csv's own URL
slugs (not the "access(1)/QF(2)/SF(2)/F(1)" guess this started from):
    round 27 -- barrages       (2 matches: 3rd-6th play in)
    round 28 -- demi-finales   (2 matches)
    round 29 -- finale         (1 match)
    round 30 -- match d'accession (1 match, Top 14 14th-place side vs. a
                Pro D2 team that has no representation anywhere in this
                pipeline's Top 14 data)

DATA-QUALITY ISSUE FOUND, RESOLVED VIA FALLBACK (not silently patched)
------------------------------------------------------------------------
62 round<=26 matches are missing entirely from matches_stats_final.csv
(dropped_matches_log.csv): 60 in 2022-2023 under Rule A "missing_data" --
56 in the well-documented rounds-11-18 gap + 4 of round 10's 7 (match_ids
64, 65, 66, 68 and 71-126) -- plus 2 in 2023-2024 rounds 1-2 under Rule B
"all_zero_stats" (match_ids 10255, 10265). Every one of these 62 IS present with a
real, non-null home_score/away_score in regular_season_stats.csv -- so
score/played/won/drawn/lost/points_for/points_against are fully
recoverable via fallback for standings purposes specifically. This does
NOT touch matches_stats_final.csv or any other feature built from it.

The bonus-point columns in the fallback rows are NOT simply reused,
though: calculate_bonus_points() in scrape_lnr.py returns a hardcoded
(0, 0) whenever ANY of (home_score, away_score, home_tries, away_tries)
is missing -- and home_tries/away_tries are missing for all but 2 of
these 62 rows (the same scrape failure that got them dropped). That
means the stored 0/0 is not "no bonus earned", it is "couldn't be
computed" silently rendered as a real-looking zero. Checked: 19 of the
62 have a score margin inside the defensive-bonus threshold (a flat
<=5 pts across every season -- see calculate_bonus_points() in
scrape_lnr.py for how that was confirmed against LNR's own live pages)
-- a real bonus point the stored 0 would silently suppress.

Resolution: for fallback rows, the DEFENSIVE bonus is recomputed here
directly from the score margin (fully knowable from score alone, no
try counts needed). The OFFENSIVE bonus (needs try counts, which
genuinely do not exist for these matches) is left at 0 -- an honest
"unknown, treated as absent" rather than a fabricated guess. Every
fallback row is logged to data/processed/standings_fallback_log.csv
(match_id, season, round, home_score, away_score, defensive bonus
recomputed for which side, and whether the offensive-bonus component is
unknown for that row) -- traceable the same way dropped_matches_log.csv
tracks the cleaning-stage drops, rather than silent.

Confirmed: every one of the 910 round<=26 matches in matches_list.csv is
recoverable from one of the two sources -- zero truly-unrecoverable rows.

STEP 1 -- standings table (data/processed/standings_by_round.csv)
---------------------------------------------------------------------
One row per (season, team, as_of_round), as_of_round running 1..27:
    as_of_round N  = cumulative record using only the regular-season
                      matches that kicked off before the FIRST kickoff of
                      round N in that season (src/processing/kickoffs.py)
                      -- the no-look-ahead guarantee. Not "round < N": a
                      postponed match keeps its round number but is played
                      later (2025-26 R3 match 11325 on 8 Nov 2025, after
                      rounds 4-9; 2021-22 R13 matches 9827-9830 in Feb
                      2022, after rounds 14-17), and the old round rule
                      counted it before it happened (changed 2026-10;
                      checked by src/analysis/leakage_guards.py).
    as_of_round 1  = the pre-season state: every team 0 played / 0
                      points, ranked 1-14 by TEAM NAME ALPHABETICALLY.
                      This is an arbitrary, explicitly-documented
                      tiebreak for a state where no result exists yet to
                      rank by -- reproducible, nothing more.
    as_of_round 27 = the FULL regular season (all of rounds 1-26) --
                      this is also the frozen "before round 27/28/29"
                      state used for playoff matches (see STEP 4 below):
                      no regular-season match is played between round 26
                      and the barrages, so there is nothing to compute
                      freshly for those three rounds -- the same settled
                      table applies to all of them.

Columns: points (win 4 / draw 2 / loss 0, PLUS that match's bonus
points), played, won, drawn, lost, points_for, points_against,
points_differential (points_for - points_against), rank.

Ranking: points descending, points_differential descending (documented
simplification of Top 14's real tiebreak procedure, which has changed
across the seasons in scope -- intended for manual spot-checking against
top14.lnr.fr/classement/{season}/j{round}, not full replication), then
team name alphabetically as a final deterministic tiebreak (needed
whenever points AND differential are still tied, round 1 included).

STEP 2 -- form (home_form / away_form)
-----------------------------------------
Average per-match points (identical points definition as STEP 1: base
win/draw/loss + bonus) over a team's last up to 5 matches STRICTLY
BEFORE this match's round -- i.e. kicked off before the round's first
kickoff, same rule as STEP 1 -- same season only. Form never bridges
seasons (confirmed design decision: squad turnover between Top 14
seasons is substantial). Ordered by kickoff (date + time from
regular_season_stats.csv / playoff_stats.csv, every match has one),
not by round number (changed 2026-10, see STEP 1).

Cold start: rounds 2-5 use whatever matches have actually been played
so far (a 1-, 2-, 3-, or 4-match partial window) rather than padding to
a fixed 5. Round 1 has no prior matches at all -- NaN, not an imputed
league-average or any other proxy (an explicit design decision: a proxy
here would itself be a mild look-ahead-adjacent choice). These NaNs are
not resolved in this script: load_features() in
src/analysis/feature_sets.py drops those matches, with no imputation.

STEP 3 -- position (home_position / away_position)
-------------------------------------------------------
Direct lookup of `rank` from the STEP 1 standings table at the
appropriate as_of_round for that match (see STEP 4 for the round 27-30
handling, which is shared across form/position/stakes).

STEP 4 -- stakes (home_has_stakes / away_has_stakes)
---------------------------------------------------------
Round 1 is NOT special-cased to NaN here, unlike form. The all-zero
standings state still ranks cleanly (alphabetically), and the
reachability formula evaluates meaningfully on it: every gap is 0 (all
14 teams tied), so it correctly yields has_stakes=1 for every team on
every boundary -- which IS the right "everyone's still in it" signal at
round 1, not a degenerate case needing a NaN carve-out.

Regular season (round <= 26) -- four-boundary reachability test:
    2nd/3rd    -- direct semi-final bye vs. barrage route
    6th/7th    -- barrage qualification vs. out of playoff contention
    12th/13th  -- safe vs. access-match zone
    13th/14th  -- access-match vs. automatic relegation

For each boundary (a, b) with b = a+1: the "opposite side" team for a
given team is whichever of rank a / rank b is NOT this team's own
current side of that line (i.e. the actual team sitting there right
now, not a fixed points cutoff). gap = abs(this team's points -
opposite-side team's points). remaining = 26 - played, per team, from
the same date-cut table (a postponed match leaves a game in hand; when
no match is outstanding this equals the old 27 - round). has_stakes = 1
if gap <= max(this team's remaining, opposite team's remaining) * 5 for
ANY of the four boundaries (5 = max points in a single match: 4 for a
win + 1 try bonus; a losing bonus point cannot combine with a win),
else 0.

The Top 14 regular season is a balanced round-robin, so teams have the
same number of matches remaining unless a postponed match has left one
with a game in hand -- hence the per-team remaining above. The test is a
reachability check on the points gap, not a full elimination calculation:
it does not look at head-to-head fixtures or the other teams' results.

Early in a season this reads has_stakes=1 for nearly every team on
nearly every boundary (remaining * 5 is large when most of the
season is still ahead) -- expected behavior, not a bug. The feature
only starts discriminating in the back third of the season.

Playoff / knockout matches (round 27-30) -- NOT run through the
reachability formula at all, on purpose. remaining = 0 there
collapses every gap to "unreachable", which reads as "no stakes" --
but that answers a question (is this team still alive in the
regular-season race) that no longer applies once the regular season has
concluded. A first-place team already through to the semis playing an
eighth-place team still has real stakes in that actual knockout match.
So instead: has_stakes = 1, HARDCODED, for every team in a round 27-30
match -- knockout-match participation is itself sufficient evidence of
stakes. This applies to BOTH sides of round 30 (match d'accession) too:
the Top 14 side has relegation on the line (arguably the single
highest-stakes match of its season) and the Pro D2 side has promotion
on the line -- both real, both hardcoded to 1, regardless of which side
has any standings data behind it.

Position and form for rounds 27-29: frozen at the end of the regular
season (position at as_of_round=27, see STEP 1; form over the last up to
5 regular-season matches). Round 30: NaN for both, both sides -- there is no Top 14
standings data to compute a form/position value from for the Pro D2
side (it isn't in this league), and the Top 14 side isn't given a
carried-over value either, unlike rounds 27-29 -- reusing the same NaN
code path already built for round 1's cold start rather than a new
special case. has_stakes is the ONE feature of the three that is NOT
gated on which side has standings data behind it at round 30 -- both
sides get 1 unconditionally, which is why no home/away or
which-side-is-Top-14 detection is needed for it.

Outputs (data/processed/):
    standings_by_round.csv    -- season, team, as_of_round, points,
                                  played, won, drawn, lost, points_for,
                                  points_against, points_differential,
                                  rank. Deliberately left in this
                                  queryable, round-indexed shape for
                                  manual spot-checking against LNR's
                                  live standings pages.
    standings_features.csv    -- match_id, season, round, home_team,
                                  away_team, home_form, away_form,
                                  home_position, away_position,
                                  home_has_stakes, away_has_stakes.
    standings_fallback_log.csv -- every round<=26 match where
                                  regular_season_stats.csv was used
                                  instead of matches_stats_final.csv,
                                  and whether its offensive-bonus
                                  component is unknown.
"""
import numpy as np
import pandas as pd

from src.processing.kickoffs import load_kickoffs, round_cutoffs
from src.utils import load_dataset, save_to_csv

REGULAR_SEASON_LAST_ROUND = 26
FROZEN_PLAYOFF_ROUND = REGULAR_SEASON_LAST_ROUND + 1  # 27: "after round 26"
ACCESSION_ROUND = 30
BARRAGES_ROUND, DEMI_FINALES_ROUND, FINALE_ROUND = 27, 28, 29
PLAYOFF_ROUNDS_HARDCODED_STAKES = {BARRAGES_ROUND, DEMI_FINALES_ROUND, FINALE_ROUND}

WIN_POINTS = 4
DRAW_POINTS = 2
LOSS_POINTS = 0

FORM_WINDOW = 5
MAX_POINTS_PER_MATCH = 5  # 4 for a win + 1 try bonus (never combines with a loss)

# (upper_rank, lower_rank) -- adjacent ranks either side of a real Top 14
# qualification/relegation line.
STAKES_BOUNDARIES = [(2, 3), (6, 7), (12, 13), (13, 14)]


def _defensive_bonus_only(season: str, home_score: float, away_score: float) -> tuple[int, int]:
    """
    Recompute ONLY the defensive bonus from the score margin (needs no
    try counts). Used for standings_fallback_log.csv rows where
    home_tries/away_tries are missing and the stored bonus_points in
    regular_season_stats.csv is therefore an unreliable hardcoded (0, 0)
    -- see module docstring. The offensive bonus is left at 0 (unknown,
    not fabricated).

    Threshold is a flat 5 points across every season -- NOT a
    season-dependent 5-vs-7 split. That split was verified wrong against
    LNR's own live match pages (2026-09) and corrected at the source in
    scrape_lnr.py's calculate_bonus_points(); mirrored here since this
    function duplicates that rule for the fallback rows specifically.
    `season` is still accepted (unused) for signature stability.
    """
    home_bonus, away_bonus = 0, 0
    threshold = 5
    diff = abs(home_score - away_score)
    if diff <= threshold:
        if home_score < away_score:
            home_bonus = 1
        elif away_score < home_score:
            away_bonus = 1
    return home_bonus, away_bonus


def _load_regular_season_results(write_log: bool = True) -> pd.DataFrame:
    """
    Every round<=26 match with match_id, season, round, home_team,
    away_team, home_score, away_score, home_bonus_points,
    away_bonus_points -- matches_stats_final.csv where present, falling
    back to regular_season_stats.csv (score real, defensive bonus
    recomputed, offensive bonus unknown-as-0) where it is not. Logs
    every fallback row to standings_fallback_log.csv (unless write_log is
    False -- used by the guard tests, which must not write files). Adds
    each match's kickoff (src/processing/kickoffs.py).
    """
    matches_list = load_dataset("processed", "matches_list.csv")
    stats_final = load_dataset("processed", "matches_stats_final.csv")
    reg = load_dataset("processed", "regular_season_stats.csv")

    matches_list = matches_list.copy()
    matches_list["home_team"] = matches_list["home_team"].astype(str).str.strip()
    matches_list["away_team"] = matches_list["away_team"].astype(str).str.strip()

    reg_season = matches_list[matches_list["round"] <= REGULAR_SEASON_LAST_ROUND].copy()

    stat_cols = ["match_id", "home_score", "away_score", "home_bonus_points", "away_bonus_points"]
    merged = reg_season.merge(stats_final[stat_cols], on="match_id", how="left")

    needs_fallback = merged["home_score"].isna()
    print(f"regular-season matches: {len(merged)}  |  missing from "
          f"matches_stats_final.csv: {int(needs_fallback.sum())}")

    fallback_rows = []
    reg_idx = reg.set_index("match_id")
    for idx in merged.index[needs_fallback]:
        mid = merged.at[idx, "match_id"]
        season = merged.at[idx, "season"]
        if mid not in reg_idx.index or pd.isna(reg_idx.at[mid, "home_score"]):
            print(f"WARNING: match {mid} ({season}, round {merged.at[idx, 'round']}) "
                  f"has no usable score in regular_season_stats.csv either -- "
                  f"left as NaN, will break standings for this team/round onward.")
            continue

        hs, as_ = reg_idx.at[mid, "home_score"], reg_idx.at[mid, "away_score"]
        h_tries = reg_idx.at[mid, "home_tries"] if "home_tries" in reg_idx.columns else np.nan
        a_tries = reg_idx.at[mid, "away_tries"] if "away_tries" in reg_idx.columns else np.nan
        offensive_unknown = pd.isna(h_tries) or pd.isna(a_tries)

        # Backup matches: the attacking bonus is set to 0 for all of them. For the 2 matches of
        # 2023-24 the try counts exist but the result is the same (no attacking bonus). For the
        # 60 matches of 2022-23 the try counts do not exist.
        h_bonus, a_bonus = _defensive_bonus_only(season, hs, as_)

        merged.at[idx, "home_score"] = hs
        merged.at[idx, "away_score"] = as_
        merged.at[idx, "home_bonus_points"] = h_bonus
        merged.at[idx, "away_bonus_points"] = a_bonus

        fallback_rows.append({
            "match_id": mid, "season": season, "round": merged.at[idx, "round"],
            "home_score": hs, "away_score": as_,
            "recomputed_home_defensive_bonus": h_bonus,
            "recomputed_away_defensive_bonus": a_bonus,
            "offensive_bonus_unknown": offensive_unknown,
        })

    fallback_log = pd.DataFrame(fallback_rows)
    print(f"standings fallback used for {len(fallback_log)} match(es) "
          f"({int(fallback_log['offensive_bonus_unknown'].sum()) if len(fallback_log) else 0} "
          f"with an unknown offensive-bonus component)")
    if write_log:
        save_to_csv(fallback_log, "standings_fallback_log.csv", "processed")

    still_missing = merged["home_score"].isna().sum()
    if still_missing:
        print(f"WARNING: {still_missing} round<=26 match(es) still have no score after "
              f"fallback -- these will be excluded from standings computation.")
    merged = merged.dropna(subset=["home_score", "away_score"]).reset_index(drop=True)

    merged = merged.merge(load_kickoffs(), on="match_id", how="left", validate="one_to_one")
    return merged[["match_id", "season", "round", "kickoff", "home_team", "away_team",
                    "home_score", "away_score", "home_bonus_points", "away_bonus_points"]]


def _match_points(win: bool, draw: bool, bonus: float) -> float:
    base = DRAW_POINTS if draw else (WIN_POINTS if win else LOSS_POINTS)
    return base + (bonus if pd.notna(bonus) else 0)


def _season_team_sets(results: pd.DataFrame) -> dict:
    teams = {}
    for season, grp in results.groupby("season"):
        teams[season] = sorted(set(grp["home_team"]) | set(grp["away_team"]))
    return teams


def build_standings_table(results: pd.DataFrame, cutoffs: dict) -> pd.DataFrame:
    """
    One row per (season, team, as_of_round) for as_of_round 1..27. Rounds
    2..26 use only matches that kicked off before the first kickoff of
    round as_of_round (cutoffs, see src/processing/kickoffs.py); 27 uses
    the full regular season (see module docstring).
    """
    team_sets = _season_team_sets(results)

    # long-format per-team-per-match points/for/against, one row per team
    # appearance (so a single match contributes two rows: home + away).
    home = results.rename(columns={
        "home_team": "team", "away_team": "opponent",
        "home_score": "scored", "away_score": "conceded",
        "home_bonus_points": "bonus",
    })[["season", "round", "kickoff", "team", "opponent", "scored", "conceded", "bonus"]]
    away = results.rename(columns={
        "away_team": "team", "home_team": "opponent",
        "away_score": "scored", "home_score": "conceded",
        "away_bonus_points": "bonus",
    })[["season", "round", "kickoff", "team", "opponent", "scored", "conceded", "bonus"]]
    appearances = pd.concat([home, away], ignore_index=True)

    appearances["win"] = appearances["scored"] > appearances["conceded"]
    appearances["draw"] = appearances["scored"] == appearances["conceded"]
    appearances["loss"] = appearances["scored"] < appearances["conceded"]
    appearances["points"] = appearances.apply(
        lambda r: _match_points(r["win"], r["draw"], r["bonus"]), axis=1
    )

    rows = []
    for season, teams in team_sets.items():
        season_apps = appearances[appearances["season"] == season]

        # as_of_round 1: pre-season, everyone at zero, alphabetical order.
        for team in teams:
            rows.append({
                "season": season, "team": team, "as_of_round": 1,
                "points": 0, "played": 0, "won": 0, "drawn": 0, "lost": 0,
                "points_for": 0, "points_against": 0, "points_differential": 0,
            })

        for as_of_round in range(2, FROZEN_PLAYOFF_ROUND + 1):
            if as_of_round == FROZEN_PLAYOFF_ROUND:
                prior = season_apps  # the full regular season (results holds rounds <= 26 only)
            else:
                prior = season_apps[season_apps["kickoff"] < cutoffs[(season, as_of_round)]]
            for team in teams:
                t = prior[prior["team"] == team]
                rows.append({
                    "season": season, "team": team, "as_of_round": as_of_round,
                    "points": t["points"].sum(),
                    "played": len(t),
                    "won": int(t["win"].sum()),
                    "drawn": int(t["draw"].sum()),
                    "lost": int(t["loss"].sum()),
                    "points_for": t["scored"].sum(),
                    "points_against": t["conceded"].sum(),
                    "points_differential": t["scored"].sum() - t["conceded"].sum(),
                })

    table = pd.DataFrame(rows)
    table = table.sort_values(
        ["season", "as_of_round", "points", "points_differential", "team"],
        ascending=[True, True, False, False, True],
    ).reset_index(drop=True)
    table["rank"] = table.groupby(["season", "as_of_round"]).cumcount() + 1

    return table


def _team_rank_lookup(standings: pd.DataFrame) -> dict:
    """(season, as_of_round, team) -> rank."""
    return {
        (r.season, r.as_of_round, r.team): r.rank
        for r in standings.itertuples()
    }


def _team_points_lookup(standings: pd.DataFrame) -> dict:
    """(season, as_of_round, team) -> points."""
    return {
        (r.season, r.as_of_round, r.team): r.points
        for r in standings.itertuples()
    }


def _rank_team_lookup(standings: pd.DataFrame) -> dict:
    """(season, as_of_round, rank) -> team."""
    return {
        (r.season, r.as_of_round, r.rank): r.team
        for r in standings.itertuples()
    }


def _team_played_lookup(standings: pd.DataFrame) -> dict:
    """(season, as_of_round, team) -> matches played."""
    return {
        (r.season, r.as_of_round, r.team): r.played
        for r in standings.itertuples()
    }


def _compute_stakes_regular_season(season, as_of_round, team, rank_of, points_of, team_at_rank,
                                   played_of) -> int:
    rank = rank_of[(season, as_of_round, team)]
    points = points_of[(season, as_of_round, team)]
    # Matches each side still has to play. A postponed match leaves a team
    # with a game in hand, so this is per team (26 - played), not the
    # round-based 27 - round; the two are equal whenever no match of either
    # team is outstanding.
    remaining = REGULAR_SEASON_LAST_ROUND - played_of[(season, as_of_round, team)]

    for a, b in STAKES_BOUNDARIES:
        opposite_rank = b if rank <= a else a
        opposite_team = team_at_rank.get((season, as_of_round, opposite_rank))
        if opposite_team is None:
            continue
        opposite_points = points_of[(season, as_of_round, opposite_team)]
        opposite_remaining = REGULAR_SEASON_LAST_ROUND - played_of[(season, as_of_round, opposite_team)]
        gap = abs(points - opposite_points)
        if gap <= max(remaining, opposite_remaining) * MAX_POINTS_PER_MATCH:
            return 1
    return 0


def build_standings_features(results: pd.DataFrame, standings: pd.DataFrame,
                              matches_list: pd.DataFrame, cutoffs: dict) -> pd.DataFrame:
    """One row per match with home/away form, position and has_stakes (see STEPS 2-4 of the module docstring)."""
    rank_of = _team_rank_lookup(standings)
    points_of = _team_points_lookup(standings)
    team_at_rank = _rank_team_lookup(standings)
    played_of = _team_played_lookup(standings)

    # form: per (season, team) sorted appearance history for rolling lookback.
    home = results.rename(columns={
        "home_team": "team", "home_score": "scored", "away_score": "conceded",
        "home_bonus_points": "bonus",
    })[["season", "kickoff", "match_id", "team", "scored", "conceded", "bonus"]]
    away = results.rename(columns={
        "away_team": "team", "away_score": "scored", "home_score": "conceded",
        "away_bonus_points": "bonus",
    })[["season", "kickoff", "match_id", "team", "scored", "conceded", "bonus"]]
    appearances = pd.concat([home, away], ignore_index=True)
    appearances["win"] = appearances["scored"] > appearances["conceded"]
    appearances["draw"] = appearances["scored"] == appearances["conceded"]
    appearances["points"] = appearances.apply(
        lambda r: _match_points(r["win"], r["draw"], r["bonus"]), axis=1
    )
    history: dict = {}
    for (season, team), grp in appearances.groupby(["season", "team"]):
        ordered = grp.sort_values(["kickoff", "match_id"])
        history[(season, team)] = list(zip(ordered["kickoff"], ordered["points"]))

    def form_before(season, team, cutoff):
        """Last up to FORM_WINDOW matches that kicked off before cutoff (None = whole regular season)."""
        hist = history.get((season, team), [])
        prior_points = [p for ko, p in hist if cutoff is None or ko < cutoff]
        if not prior_points:
            return np.nan
        window = prior_points[-FORM_WINDOW:]
        return sum(window) / len(window)

    matches_list = matches_list.copy()
    matches_list["home_team"] = matches_list["home_team"].astype(str).str.strip()
    matches_list["away_team"] = matches_list["away_team"].astype(str).str.strip()

    rows = []
    for m in matches_list.itertuples():
        season, round_ = m.season, m.round
        home_team, away_team = m.home_team, m.away_team

        if round_ <= REGULAR_SEASON_LAST_ROUND:
            as_of_round = round_
            home_form = form_before(season, home_team, cutoffs[(season, round_)])
            away_form = form_before(season, away_team, cutoffs[(season, round_)])
            home_pos = rank_of.get((season, as_of_round, home_team), np.nan)
            away_pos = rank_of.get((season, as_of_round, away_team), np.nan)
            # Round 1 is NOT special-cased to NaN here: the all-zero
            # standings state still ranks cleanly (alphabetically), and
            # the reachability formula evaluates meaningfully -- every
            # gap is 0 (all teams tied), so it correctly yields 1 for
            # every team on every boundary. That IS the expected
            # "everyone's still in it" signal at round 1, not a
            # degenerate case -- unlike form, which has no prior match
            # to average and must genuinely be NaN.
            home_stakes = _compute_stakes_regular_season(
                season, as_of_round, home_team, rank_of, points_of, team_at_rank, played_of)
            away_stakes = _compute_stakes_regular_season(
                season, as_of_round, away_team, rank_of, points_of, team_at_rank, played_of)

        elif round_ in PLAYOFF_ROUNDS_HARDCODED_STAKES:
            as_of_round = FROZEN_PLAYOFF_ROUND
            home_form = form_before(season, home_team, None)
            away_form = form_before(season, away_team, None)
            home_pos = rank_of.get((season, as_of_round, home_team), np.nan)
            away_pos = rank_of.get((season, as_of_round, away_team), np.nan)
            home_stakes = away_stakes = 1

        elif round_ == ACCESSION_ROUND:
            # No standings data exists for the Pro D2 side, so form/
            # position stay NaN for both sides (same NaN code path as
            # round 1's cold start) -- but has_stakes is NOT gated on
            # that: both the Top 14 side (relegation) and the Pro D2
            # side (promotion) have real stakes in this match, so both
            # get 1 unconditionally, with no need to determine which
            # side is which.
            home_form = away_form = np.nan
            home_pos = away_pos = np.nan
            home_stakes = away_stakes = 1

        else:
            # round outside 1-30 entirely, or a round-30-adjacent oddity -- shouldn't occur.
            print(f"WARNING: match {m.match_id} has an unrecognised round {round_} "
                  f"for {season} -- all standings features left NaN.")
            home_form = away_form = np.nan
            home_pos = away_pos = np.nan
            home_stakes = away_stakes = np.nan

        rows.append({
            "match_id": m.match_id, "season": season, "round": round_,
            "home_team": home_team, "away_team": away_team,
            "home_form": home_form, "away_form": away_form,
            "home_position": home_pos, "away_position": away_pos,
            "home_has_stakes": home_stakes, "away_has_stakes": away_stakes,
        })

    return pd.DataFrame(rows)


def calculate_standings():
    """Build and save standings_by_round.csv and standings_features.csv. Returns (standings, features)."""
    matches_list = load_dataset("processed", "matches_list.csv")
    results = _load_regular_season_results()
    cutoffs = round_cutoffs(matches_list, load_kickoffs())

    standings = build_standings_table(results, cutoffs)
    features = build_standings_features(results, standings, matches_list, cutoffs)

    print("=" * 72)
    print(f"standings_by_round.csv: {len(standings)} rows "
          f"({standings['season'].nunique()} seasons x up to 14 teams x 27 as_of_round states)")
    print(f"standings_features.csv: {len(features)} rows (1 per match in matches_list.csv)")
    print(f"  home_has_stakes value counts:\n{features['home_has_stakes'].value_counts(dropna=False)}")
    print("=" * 72)

    save_to_csv(standings, "standings_by_round.csv", "processed")
    save_to_csv(features, "standings_features.csv", "processed")
    return standings, features


if __name__ == "__main__":
    calculate_standings()
