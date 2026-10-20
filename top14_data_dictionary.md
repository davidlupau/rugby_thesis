# top14_complete.csv — Data Dictionary

870 matches × 80 features, produced by `assemble_final_dataset.py`. Ordered alphabetically by column name.

> **Excluded as data leakage** (literal arithmetic components of the match's own score — see Methodology, "Data leakage exclusion"): `home_bonus_points`, `away_bonus_points`, `home_penalties_scored`, `away_penalties_scored`.
>
> **Kept as raw match data, not as a feature of the match itself**: `home_score`, `away_score`, `home_tries`, `away_tries`. These are retained only so the ML phase can build rolling averages of a team's *previous* matches from them (the same leakage-safe pattern as `home_form`/`away_form`) — they must never be used as a feature of the current match.

| Feature | Type | Description | Source |
|---|---|---|---|
| `away_absence_coefficient` | Float (0 – ~1+, uncapped) | Sum of the away team's absent internationally-called-up players' shrinkage-weighted importance for this match's round, divided by 15. Near-zero outside international windows. A player's weight and club use only matches that kicked off before the first kickoff of this round (club falls back to his whole-season club if he has no earlier appearance). | calculate_players_away.py |
| `away_euro_congestion` | Boolean (0/1) | 1 if the away team played a European Cup pool or knockout match within ±1 week of this match. | calculate_european_congestion.py |
| `away_form` | Float (avg. league points/match) | Away team's average league points (win=4, draw=2, loss=0, + bonus points) over its last 5 matches, reset each season. NaN in round 1 (no prior-round history) and round 30 (opponent is outside the Top14 standings table). Points system: win 4, draw 2, loss 0, plus 1 attacking bonus point (at least 3 more tries than the opponent) and 1 defensive bonus point (loss by 5 points or less). Average over the last up to 5 matches of the season that kicked off before the first kickoff of this match's round (rounds 2-5: the matches played so far), ordered by kickoff; rounds 27-29 use the end-of-regular-season state. A postponed match counts only from the first round that starts after it was actually played. For 60 matches of 2022-23 that are missing in the match statistics, the score comes from a backup source without try counts and the attacking bonus is counted as 0. | calculate_standings.py |
| `away_has_stakes` | Boolean (0/1) | 1 if the away team could still mathematically reach one of Top14's four meaningful standings boundaries (qualification or relegation) at this round. Uses the same date-cut table as position; matches left = 26 - matches played, per team (a postponed match is a game in hand). Rounds 27-30: always 1. | calculate_standings.py |
| `away_kicks` | Integer (count) | Kicks in play by the away team. | LNR match statistics |
| `away_knockons` | Integer (count) | Knock-ons committed by the away team. | LNR match statistics |
| `away_line_breaks` | Integer (count) | Line breaks made by the away team. | LNR match statistics |
| `away_lineouts_opponents_won` | Integer (count) | Lineouts won by the away team on the home team's own throw. | LNR match statistics |
| `away_lineouts_own_won` | Integer (count) | Lineouts won by the away team on its own throw. | LNR match statistics |
| `away_lineouts_played` | Integer (count) | Total lineouts contested on the away team's own throw. | LNR match statistics |
| `away_offloads` | Integer (count) | Offloads made by the away team. | LNR match statistics |
| `away_passes` | Integer (count) | Passes made by the away team. | LNR match statistics |
| `away_penalties_conceded` | Integer (count) | Penalties conceded by the away team. Retained as a discipline/process indicator, distinct from scored penalties (excluded as leakage — see Methodology). | LNR match statistics |
| `away_position` | Integer (1–14) | Away team's league position immediately before this round: table of the regular-season matches that kicked off before the round's first kickoff (a postponed match is not counted until it has been played). NaN for round 30 (opponent is outside the Top14 standings table). Round 1: not empty, rank is alphabetical because all teams have 0 points. Tie break used: points, then points difference, then team name (a simplification of the official rules). Rounds 27-29 use the final regular-season table. | calculate_standings.py |
| `away_possession_opponent_22` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession 22m adverses", as published by LNR. Home + away = 100. | LNR match statistics |
| `away_possession_opponent_half` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession dans le camp adverse", as published by LNR. Home + away = 100. Caution: in the data this value falls with territory (correlation -0.98) and is almost equal to 100 minus territory, which is not what the label suggests. See own_half. Meaning not confirmed. | LNR match statistics |
| `away_possession_own_half` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession dans son camp", as published by LNR. Home + away = 100. Caution: in the data this value rises with territory (correlation +0.62), which is not what the label suggests. The two "half" labels may be reversed on the LNR side. Meaning not confirmed. | LNR match statistics |
| `away_red_cards` | Integer (count) | Red cards received by the away team. | LNR match statistics |
| `away_score` | Integer (points) | Away team's final match score. Raw match data, not a feature of this match — used only to build rolling averages of the away team's previous matches (see Methodology note above). | LNR match statistics |
| `away_scrums_lost` | Integer (count) | Scrums lost by the away team on its own put-in. | LNR match statistics |
| `away_scrums_played` | Integer (count) | Scrums contested on the away team's own put-in. | LNR match statistics |
| `away_scrums_reset` | Integer (count) | Scrums reset (collapsed and re-set) on the away team's own put-in. | LNR match statistics |
| `away_scrums_won` | Integer (count) | Scrums won by the away team on its own put-in. | LNR match statistics |
| `away_tackles_made` | Integer (count) | Tackles completed by the away team. | LNR match statistics |
| `away_tackles_missed` | Integer (count) | Tackles missed by the away team. | LNR match statistics |
| `away_tackles_off_made` | Integer (count) | Offensive/dominant tackles made by the away team. | LNR match statistics |
| `away_team` | Categorical (string) | Away team name. | LNR match statistics |
| `away_territory` | Float (%) | Home team's share of the two teams' combined territory (LNR label "Occupation"), as published by LNR. Home + away = 100 (away = 100 minus home). | LNR match statistics |
| `away_tries` | Integer (count) | Tries scored by the away team. Raw match data, not a feature of this match — used only to build rolling averages of the away team's previous matches (see Methodology note above). | LNR match statistics |
| `away_travel_distance_km` | Float (km) | Straight-line (haversine) distance between the away team's registered home venue and the actual match venue. | calculate_travel.py |
| `away_turnovers` | Integer (count) | Turnovers won by the away team. | LNR match statistics |
| `away_yellow_cards` | Integer (count) | Yellow cards received by the away team. | LNR match statistics |
| `cloud_cover` | Integer (%) | Cloud cover at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `home_absence_coefficient` | Float (0 – ~1+, uncapped) | Sum of the home team's absent internationally-called-up players' shrinkage-weighted importance for this match's round, divided by 15. Near-zero outside international windows. Weight and club: same before-the-round rule as away_absence_coefficient. The thesis's core novel feature. | calculate_players_away.py |
| `home_euro_congestion` | Boolean (0/1) | 1 if the home team played a European Cup pool or knockout match within ±1 week of this match. | calculate_european_congestion.py |
| `home_form` | Float (avg. league points/match) | Home team's average league points over its last 5 matches, reset each season. NaN in round 1 and round 30 (see away_form). Points system: win 4, draw 2, loss 0, plus 1 attacking bonus point (at least 3 more tries than the opponent) and 1 defensive bonus point (loss by 5 points or less). Average over the last up to 5 matches of the season that kicked off before the first kickoff of this match's round (rounds 2-5: the matches played so far), ordered by kickoff; rounds 27-29 use the end-of-regular-season state. A postponed match counts only from the first round that starts after it was actually played. For 60 matches of 2022-23 that are missing in the match statistics, the score comes from a backup source without try counts and the attacking bonus is counted as 0. | calculate_standings.py |
| `home_has_stakes` | Boolean (0/1) | 1 if the home team could still mathematically reach one of Top14's four meaningful standings boundaries at this round (same rule as away_has_stakes). | calculate_standings.py |
| `home_kicks` | Integer (count) | Kicks in play by the home team. | LNR match statistics |
| `home_knockons` | Integer (count) | Knock-ons committed by the home team. | LNR match statistics |
| `home_line_breaks` | Integer (count) | Line breaks made by the home team. | LNR match statistics |
| `home_lineouts_opponents_won` | Integer (count) | Lineouts won by the home team on the away team's own throw. | LNR match statistics |
| `home_lineouts_own_won` | Integer (count) | Lineouts won by the home team on its own throw. | LNR match statistics |
| `home_lineouts_played` | Integer (count) | Total lineouts contested on the home team's own throw. | LNR match statistics |
| `home_offloads` | Integer (count) | Offloads made by the home team. | LNR match statistics |
| `home_passes` | Integer (count) | Passes made by the home team. | LNR match statistics |
| `home_penalties_conceded` | Integer (count) | Penalties conceded by the home team. Retained as a discipline/process indicator (see away_penalties_conceded). | LNR match statistics |
| `home_position` | Integer (1–14) | Home team's league position immediately before this round (same date-cut table as away_position). NaN for round 30 (see away_position). Round 1: not empty, rank is alphabetical because all teams have 0 points. Tie break used: points, then points difference, then team name (a simplification of the official rules). Rounds 27-29 use the final regular-season table. | calculate_standings.py |
| `home_possession_opponent_22` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession 22m adverses", as published by LNR. Home + away = 100. | LNR match statistics |
| `home_possession_opponent_half` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession dans le camp adverse", as published by LNR. Home + away = 100. Caution: in the data this value falls with territory (correlation -0.98) and is almost equal to 100 minus territory, which is not what the label suggests. See own_half. Meaning not confirmed. | LNR match statistics |
| `home_possession_own_half` | Float (%) | Home team's share of the two teams' combined value of the LNR bar "Possession dans son camp", as published by LNR. Home + away = 100. Caution: in the data this value rises with territory (correlation +0.62), which is not what the label suggests. The two "half" labels may be reversed on the LNR side. Meaning not confirmed. | LNR match statistics |
| `home_red_cards` | Integer (count) | Red cards received by the home team. | LNR match statistics |
| `home_score` | Integer (points) | Home team's final match score. Raw match data, not a feature of this match — used only to build rolling averages of the home team's previous matches (see Methodology note above). | LNR match statistics |
| `home_scrums_lost` | Integer (count) | Scrums lost by the home team on its own put-in. | LNR match statistics |
| `home_scrums_played` | Integer (count) | Scrums contested on the home team's own put-in. | LNR match statistics |
| `home_scrums_reset` | Integer (count) | Scrums reset (collapsed and re-set) on the home team's own put-in. | LNR match statistics |
| `home_scrums_won` | Integer (count) | Scrums won by the home team on its own put-in. | LNR match statistics |
| `home_tackles_made` | Integer (count) | Tackles completed by the home team. | LNR match statistics |
| `home_tackles_missed` | Integer (count) | Tackles missed by the home team. | LNR match statistics |
| `home_tackles_off_made` | Integer (count) | Offensive/dominant tackles made by the home team. | LNR match statistics |
| `home_team` | Categorical (string) | Home team name. | LNR match statistics |
| `home_territory` | Float (%) | Home team's share of the two teams' combined territory (LNR label "Occupation"), as published by LNR. Home + away = 100 (away = 100 minus home). | LNR match statistics |
| `home_travel_distance_km` | Float (km) | Straight-line (haversine) distance between the home team's registered home venue and the actual match venue. 0 for standard fixtures; non-zero for the 17 relocated matches and for semi-final/final rounds (neutral venue). | calculate_travel.py |
| `home_tries` | Integer (count) | Tries scored by the home team. Raw match data, not a feature of this match — used only to build rolling averages of the home team's previous matches (see Methodology note above). | LNR match statistics |
| `home_turnovers` | Integer (count) | Turnovers won by the home team. | LNR match statistics |
| `home_yellow_cards` | Integer (count) | Yellow cards received by the home team. | LNR match statistics |
| `humidity` | Integer (%) | Relative humidity at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `is_day` | Boolean (0/1) | 1 if kickoff occurred during daylight hours. | Open-Meteo Historical Weather API |
| `is_neutral_venue` | Boolean (0/1) | 1 only for semi-final and final matches (rounds 28–29), the only rounds where neither team plays at its own registered venue. | calculate_travel.py |
| `is_playoff` | Boolean (0/1) | 1 for playoff/knockout matches (round ≥ 27: barrage, semi-final, final, accession). Confirmed to flag exactly the same 22 matches as `round >= 27` in this 870-row table. | matches_list.csv |
| `match_date` | Date (YYYY-MM-DD) | Match date. | LNR match statistics |
| `match_id` | Integer (unique identifier) | LNR's internal unique match identifier. Primary key for all merges in the pipeline. | LNR match statistics |
| `match_time` | Time (HH:MM) | Kickoff time. | LNR match statistics |
| `precipitation` | Float (mm) | Total precipitation at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `rain` | Float (mm) | Rain only (excludes snow) at kickoff. | Open-Meteo Historical Weather API |
| `result` | Categorical (home_win / draw / away_win) | Match outcome. Derived from home_score − away_score; the target variable for classification. | assemble_final_dataset.py |
| `round` | Integer (1–30) | Round number within the season. 1–26: regular season. 27: barrage. 28: semi-final. 29: final. 30: access/relegation match. | LNR match statistics |
| `score_diff` | Integer | home_score minus away_score. Bonus points and scored penalties are excluded as data leakage; raw scores and tries are kept, but only as raw match data for building rolling averages of previous matches, never as a feature of this match (see Methodology, data leakage exclusion). | assemble_final_dataset.py |
| `season` | Categorical (string, e.g. "2021-2022") | Top14 season. | LNR match statistics |
| `temperature` | Float (°C) | Air temperature at 2m height, at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `wind_speed` | Float (km/h) | Wind speed at 10m height, at kickoff. | Open-Meteo Historical Weather API |

---

# top14_features.csv — Additional Columns

870 rows × 130 columns, produced by `src/analysis/build_rolling_features.py`. A **separate file** from `top14_complete.csv` — every column above is carried over unchanged, plus the 50 `roll_` columns below. `top14_complete.csv` itself is never modified; this file exists purely for ML-phase feature inspection (run standalone: `python3 -m src.analysis.build_rolling_features`).

> **Rolling-feature rule** (same shape as `home_form`/`away_form`, but a separate, unshared constant — `ROLLING_WINDOW` in `src/constants.py`, not `FORM_WINDOW`): for every match, each team's own average over its last up to 5 matches, strictly before this one, same season only (resets every season). Round 1 (and any team's first-ever appearance in a season) is `NaN` — no imputation, no carry-over from the previous season. Rounds 2–5 use a partial window (2, 3, or 4 prior matches) rather than `NaN`. Ordered by `match_date` (tie-break `match_id`), **not** by round number — unlike form — because a handful of rescheduled matches have a round label that doesn't match chronological order; this file's ordering reflects what actually happened.
>
> These are raw-stat averages of **previous** matches only — never a statistic of the match being predicted.

| Feature | Type | Description | Source |
|---|---|---|---|
| `away_roll_kicks` | Float | Rolling mean of kicks in play, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_knockons` | Float | Rolling mean of knock-ons committed, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_line_breaks` | Float | Rolling mean of line breaks made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_lineout_win_rate` | Float | Rolling mean of the team's own per-match lineout win rate on its own throw (lineouts won / lineouts played; NaN for a match with 0 lineouts), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_lineouts_opponents_won` | Float | Rolling mean of lineouts the team won on the opponent's throw, over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_margin` | Float | Rolling mean of the team's own points-scored-minus-points-conceded margin, over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_offloads` | Float | Rolling mean of offloads made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_passes` | Float | Rolling mean of passes made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_penalties_conceded` | Float | Rolling mean of penalties conceded, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_points_conceded` | Float | Rolling mean of points conceded (the opponent's score), over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_points_scored` | Float | Rolling mean of points scored, over the team's last up to 5 previous matches. Built from home_score/away_score (its own side), which are themselves raw match data on top14_complete.csv, never a feature of their own match. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_possession_opponent_22` | Float | Rolling mean of the team's own possession-in-opponent-22 % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_possession_opponent_half` | Float | Rolling mean of the team's own possession-in-opponent-half % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_possession_own_half` | Float | Rolling mean of the team's own possession-in-own-half % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_red_cards` | Float | Rolling mean of red cards received, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_scrum_reset_rate` | Float | Rolling mean of the team's own per-match scrum reset rate (scrums reset / scrums played; NaN for a match with 0 scrums), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_scrum_win_rate` | Float | Rolling mean of the team's own per-match scrum win rate (scrums won / scrums played; NaN for a match with 0 scrums, not imputed), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_tackle_success_rate` | Float | Rolling mean of the team's own per-match tackle success rate (made / (made + missed)), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_tackles_made` | Float | Rolling mean of tackles completed, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_tackles_off_made` | Float | Rolling mean of offensive/dominant tackles made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_territory` | Float | Rolling mean of the team's own territory % over its last up to 5 previous matches (same season, strictly before this one). NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_tries` | Float | Rolling mean of tries scored, over the team's last up to 5 previous matches. Built from home_tries/away_tries, which are themselves raw match data on top14_complete.csv, never a feature of their own match. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_turnovers` | Float | Rolling mean of turnovers won, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_win_rate` | Float | Rolling mean of the team's own win indicator (1 = win, 0 = draw or loss), i.e. its win rate over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `away_roll_yellow_cards` | Float | Rolling mean of yellow cards received, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_kicks` | Float | Rolling mean of kicks in play, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_knockons` | Float | Rolling mean of knock-ons committed, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_line_breaks` | Float | Rolling mean of line breaks made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_lineout_win_rate` | Float | Rolling mean of the team's own per-match lineout win rate on its own throw (lineouts won / lineouts played; NaN for a match with 0 lineouts), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_lineouts_opponents_won` | Float | Rolling mean of lineouts the team won on the opponent's throw, over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_margin` | Float | Rolling mean of the team's own points-scored-minus-points-conceded margin, over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_offloads` | Float | Rolling mean of offloads made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_passes` | Float | Rolling mean of passes made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_penalties_conceded` | Float | Rolling mean of penalties conceded, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_points_conceded` | Float | Rolling mean of points conceded (the opponent's score), over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_points_scored` | Float | Rolling mean of points scored, over the team's last up to 5 previous matches. Built from home_score/away_score (its own side), which are themselves raw match data on top14_complete.csv, never a feature of their own match. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_possession_opponent_22` | Float | Rolling mean of the team's own possession-in-opponent-22 % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_possession_opponent_half` | Float | Rolling mean of the team's own possession-in-opponent-half % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_possession_own_half` | Float | Rolling mean of the team's own possession-in-own-half % over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_red_cards` | Float | Rolling mean of red cards received, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_scrum_reset_rate` | Float | Rolling mean of the team's own per-match scrum reset rate (scrums reset / scrums played; NaN for a match with 0 scrums), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_scrum_win_rate` | Float | Rolling mean of the team's own per-match scrum win rate (scrums won / scrums played; NaN for a match with 0 scrums, not imputed), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_tackle_success_rate` | Float | Rolling mean of the team's own per-match tackle success rate (made / (made + missed)), over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_tackles_made` | Float | Rolling mean of tackles completed, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_tackles_off_made` | Float | Rolling mean of offensive/dominant tackles made, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_territory` | Float | Rolling mean of the team's own territory % over its last up to 5 previous matches (same season, strictly before this one). NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_tries` | Float | Rolling mean of tries scored, over the team's last up to 5 previous matches. Built from home_tries/away_tries, which are themselves raw match data on top14_complete.csv, never a feature of their own match. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_turnovers` | Float | Rolling mean of turnovers won, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_win_rate` | Float | Rolling mean of the team's own win indicator (1 = win, 0 = draw or loss), i.e. its win rate over its last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |
| `home_roll_yellow_cards` | Float | Rolling mean of yellow cards received, over the team's last up to 5 previous matches. NaN for a team's first-ever appearance in a season (no prior match to average). | build_rolling_features.py |

