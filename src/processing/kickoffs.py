"""
Kickoff times and the "before this round" cut-off shared by every
history-based feature built from round-level tables (calculate_standings.py:
position, has_stakes, form; calculate_players_away.py: minutes-shrinkage
weights and club assignment).

The rule (2026-10): a match may only be used in a feature of match M if
it kicked off strictly before the FIRST kickoff of M's round (same
season). "A smaller round number" is NOT the rule: a postponed match keeps
its original round number but is played weeks later, e.g. 2025-26 round 3
Toulon v La Rochelle (match_id 11325, played 2025-11-08, after rounds 4-9)
and 2021-22 round 13 (match_ids 9827-9830, played 11-12 Feb 2022, after
rounds 14-17 had started). Comparing against the round's first kickoff (not M's own
kickoff) keeps the round-level design: every match of a round sees the
same history.

Kickoffs come from regular_season_stats.csv (910 matches, round <= 26)
and playoff_stats.csv (30 matches, rounds 27-30) -- together exactly the
940 matches of matches_list.csv, every one with a date and a time
(confirmed 2026-10; identical to matches_stats_final.csv and
matches_stats_raw.csv wherever they overlap).
"""

import pandas as pd

from src.utils import load_dataset

KICKOFF_SOURCES = ["regular_season_stats.csv", "playoff_stats.csv"]


def load_kickoffs() -> pd.DataFrame:
    """match_id -> kickoff (datetime64, match_date + match_time), one row per match."""
    parts = [load_dataset("processed", f)[["match_id", "match_date", "match_time"]] for f in KICKOFF_SOURCES]
    kickoffs = pd.concat(parts, ignore_index=True)
    if kickoffs["match_id"].duplicated().any():
        raise ValueError("a match_id appears in more than one kickoff source")
    kickoffs["kickoff"] = pd.to_datetime(kickoffs["match_date"] + " " + kickoffs["match_time"])
    if kickoffs["kickoff"].isna().any():
        raise ValueError("a match has no usable date/time")
    return kickoffs[["match_id", "kickoff"]]


def round_cutoffs(matches_list: pd.DataFrame, kickoffs: pd.DataFrame) -> dict:
    """
    (season, round) -> first kickoff of that round. A match is "before
    round N" if its kickoff is strictly earlier than this value.
    """
    merged = matches_list[["match_id", "season", "round"]].merge(kickoffs, on="match_id", how="left")
    missing = merged.loc[merged["kickoff"].isna(), "match_id"].tolist()
    if missing:
        raise ValueError(f"no kickoff for match_id(s) {missing[:10]}")
    first = merged.groupby(["season", "round"])["kickoff"].min()
    return {(season, int(round_)): ko for (season, round_), ko in first.items()}
