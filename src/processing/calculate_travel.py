"""
Build the travel-distance contextual feature: how far each team's own
squad had to travel to reach the actual match venue.

Sources:
    data/processed/matches_list.csv
        match_id -> season, round, venue (actual match venue, a
        stadium_name string -- corrected at the source for the 17
        relocated matches; see venue_correction_log.csv), home_team,
        away_team.
    data/reference/teams.csv
        team_name -> venue (that team's own registered home stadium,
        a stadium_name string).
    data/reference/venues.csv
        stadium_name -> latitude, longitude. The join key between the
        two files above and this one is the stadium_name string --
        there is no venue_id column on either matches_list.csv or
        teams.csv.

For every match:
    1. Resolve the actual match venue's coordinates (matches_list.csv's
       venue -> venues.csv).
    2. Resolve home_team's and away_team's own registered venue's
       coordinates (teams.csv's venue -> venues.csv).
    3. home_travel_distance_km = haversine(home team's own venue,
       actual match venue). Non-zero only when the home team is not
       playing at its own ground (the 17 corrected matches, and the
       neutral-venue playoff rounds).
    4. away_travel_distance_km = haversine(away team's own venue,
       actual match venue).
    5. is_neutral_venue = 1 for rounds 28-29 (semifinals + final),
       0 otherwise.

Any venue string in matches_list.csv or teams.csv that doesn't match a
venues.csv stadium_name exactly is a bug (trailing whitespace, accent
mismatch, stale sponsor name, ...) -- this module stops and reports it
rather than silently dropping or guessing.

Output: data/processed/travel.csv
    match_id, home_travel_distance_km, away_travel_distance_km,
    is_neutral_venue
"""

import math
import sys

import pandas as pd

from src.utils import load_dataset, save_to_csv

EARTH_RADIUS_KM = 6371
NEUTRAL_ROUNDS = {28, 29}


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two coordinates, in km."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))
    return EARTH_RADIUS_KM * c


def _check_unmatched_venues(matches, team_venue, venue_coords):
    unmatched_match_venues = sorted(set(matches.loc[~matches["venue"].isin(venue_coords), "venue"]))

    unmatched_team_venues = set()
    for team_name, stadium in team_venue.items():
        if stadium not in venue_coords:
            unmatched_team_venues.add((team_name, stadium))

    if unmatched_match_venues or unmatched_team_venues:
        print("STOPPED: unmatched venue strings found -- fix the join before proceeding.", file=sys.stderr)
        if unmatched_match_venues:
            print("  matches_list.csv venue values with no venues.csv match:", file=sys.stderr)
            for v in unmatched_match_venues:
                print(f"    {v!r}", file=sys.stderr)
        if unmatched_team_venues:
            print("  teams.csv venue values with no venues.csv match:", file=sys.stderr)
            for team, v in sorted(unmatched_team_venues):
                print(f"    {team!r} -> {v!r}", file=sys.stderr)
        sys.exit(1)


def calculate_travel() -> pd.DataFrame:
    """Build and save travel.csv (see module docstring). Returns the table."""
    matches = load_dataset("processed", "matches_list.csv")
    teams = load_dataset("reference", "teams.csv")
    venues = load_dataset("reference", "venues.csv")

    venue_coords = venues.set_index("stadium_name")[["latitude", "longitude"]].apply(tuple, axis=1).to_dict()
    team_venue = teams.set_index("team_name")["venue"].to_dict()

    _check_unmatched_venues(matches, team_venue, venue_coords)

    rows = []
    for _, m in matches.iterrows():
        match_lat, match_lon = venue_coords[m["venue"]]
        home_lat, home_lon = venue_coords[team_venue[m["home_team"]]]
        away_lat, away_lon = venue_coords[team_venue[m["away_team"]]]

        rows.append({
            "match_id": m["match_id"],
            "home_travel_distance_km": round(haversine_km(home_lat, home_lon, match_lat, match_lon), 1),
            "away_travel_distance_km": round(haversine_km(away_lat, away_lon, match_lat, match_lon), 1),
            "is_neutral_venue": 1 if int(m["round"]) in NEUTRAL_ROUNDS else 0,
        })

    travel = pd.DataFrame(rows, columns=["match_id", "home_travel_distance_km",
                                          "away_travel_distance_km", "is_neutral_venue"])

    print("=" * 72)
    print(f"travel.csv: {len(travel)} rows (1 per match in matches_list.csv)")
    print(f"  is_neutral_venue value counts:\n{travel['is_neutral_venue'].value_counts(dropna=False)}")
    print("=" * 72)

    save_to_csv(travel, "travel.csv", "processed")
    return travel


if __name__ == "__main__":
    calculate_travel()
