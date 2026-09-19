# top14_complete.csv — Data Dictionary

870 matches × 75 features, produced by `assemble_final_dataset.py`. Ordered alphabetically by column name.

> **Excluded as data leakage** (literal arithmetic components of the match's own score — see Methodology, "Data leakage exclusion"): `home_score`, `away_score`, `home_tries`, `away_tries`, `home_bonus_points`, `away_bonus_points`, `home_penalties_scored`, `away_penalties_scored`.

| Feature | Type | Description | Source |
|---|---|---|---|
| `away_absence_coefficient` | Float (0 – ~1+, uncapped) | Sum of the away team's absent internationally-called-up players' shrinkage-weighted importance for this match's round, divided by 15. Near-zero outside international windows. | calculate_players_away.py |
| `away_euro_congestion` | Boolean (0/1) | 1 if the away team played a European Cup pool or knockout match within ±1 week of this match. | calculate_european_congestion.py |
| `away_form` | Float (avg. league points/match) | Away team's average league points (win=4, draw=2, loss=0, + bonus points) over its last 5 matches, reset each season. NaN in round 1 (no prior-round history) and round 30 (opponent is outside the Top14 standings table). | calculate_standings.py |
| `away_has_stakes` | Boolean (0/1) | 1 if the away team could still mathematically reach one of Top14's four meaningful standings boundaries (qualification or relegation) at this round. | calculate_standings.py |
| `away_kicks` | Integer (count) | Kicks in play by the away team. | LNR match statistics |
| `away_knockons` | Integer (count) | Knock-ons committed by the away team. | LNR match statistics |
| `away_line_breaks` | Integer (count) | Line breaks made by the away team. | LNR match statistics |
| `away_lineouts_opponents_won` | Integer (count) | Lineouts won by the away team on the home team's own throw. | LNR match statistics |
| `away_lineouts_own_won` | Integer (count) | Lineouts won by the away team on its own throw. | LNR match statistics |
| `away_lineouts_played` | Integer (count) | Total lineouts contested on the away team's own throw. | LNR match statistics |
| `away_offloads` | Integer (count) | Offloads made by the away team. | LNR match statistics |
| `away_passes` | Integer (count) | Passes made by the away team. | LNR match statistics |
| `away_penalties_conceded` | Integer (count) | Penalties conceded by the away team. Retained as a discipline/process indicator, distinct from scored penalties (excluded as leakage — see Methodology). | LNR match statistics |
| `away_position` | Integer (1–14) | Away team's league position immediately before this round. NaN for round 30 (opponent is outside the Top14 standings table). | calculate_standings.py |
| `away_possession_opponent_22` | Float (%) | Share of match time the away team held possession inside the home team's 22m. | LNR match statistics |
| `away_possession_opponent_half` | Float (%) | Share of match time the away team held possession in the home team's half. | LNR match statistics |
| `away_possession_own_half` | Float (%) | Share of match time the away team held possession in its own half. | LNR match statistics |
| `away_red_cards` | Integer (count) | Red cards received by the away team. | LNR match statistics |
| `away_scrums_lost` | Integer (count) | Scrums lost by the away team on its own put-in. | LNR match statistics |
| `away_scrums_played` | Integer (count) | Scrums contested on the away team's own put-in. | LNR match statistics |
| `away_scrums_reset` | Integer (count) | Scrums reset (collapsed and re-set) on the away team's own put-in. | LNR match statistics |
| `away_scrums_won` | Integer (count) | Scrums won by the away team on its own put-in. | LNR match statistics |
| `away_tackles_made` | Integer (count) | Tackles completed by the away team. | LNR match statistics |
| `away_tackles_missed` | Integer (count) | Tackles missed by the away team. | LNR match statistics |
| `away_tackles_off_made` | Integer (count) | Offensive/dominant tackles made by the away team. | LNR match statistics |
| `away_team` | Categorical (string) | Away team name. | LNR match statistics |
| `away_territory` | Float (%) | Share of match time played in the home team's territory (away team's territorial dominance). | LNR match statistics |
| `away_travel_distance_km` | Float (km) | Straight-line (haversine) distance between the away team's registered home venue and the actual match venue. | calculate_travel.py |
| `away_turnovers` | Integer (count) | Turnovers won by the away team. | LNR match statistics |
| `away_yellow_cards` | Integer (count) | Yellow cards received by the away team. | LNR match statistics |
| `cloud_cover` | Integer (%) | Cloud cover at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `home_absence_coefficient` | Float (0 – ~1+, uncapped) | Sum of the home team's absent internationally-called-up players' shrinkage-weighted importance for this match's round, divided by 15. Near-zero outside international windows. The thesis's core novel feature. | calculate_players_away.py |
| `home_euro_congestion` | Boolean (0/1) | 1 if the home team played a European Cup pool or knockout match within ±1 week of this match. | calculate_european_congestion.py |
| `home_form` | Float (avg. league points/match) | Home team's average league points over its last 5 matches, reset each season. NaN in round 1 and round 30 (see away_form). | calculate_standings.py |
| `home_has_stakes` | Boolean (0/1) | 1 if the home team could still mathematically reach one of Top14's four meaningful standings boundaries at this round. | calculate_standings.py |
| `home_kicks` | Integer (count) | Kicks in play by the home team. | LNR match statistics |
| `home_knockons` | Integer (count) | Knock-ons committed by the home team. | LNR match statistics |
| `home_line_breaks` | Integer (count) | Line breaks made by the home team. | LNR match statistics |
| `home_lineouts_opponents_won` | Integer (count) | Lineouts won by the home team on the away team's own throw. | LNR match statistics |
| `home_lineouts_own_won` | Integer (count) | Lineouts won by the home team on its own throw. | LNR match statistics |
| `home_lineouts_played` | Integer (count) | Total lineouts contested on the home team's own throw. | LNR match statistics |
| `home_offloads` | Integer (count) | Offloads made by the home team. | LNR match statistics |
| `home_passes` | Integer (count) | Passes made by the home team. | LNR match statistics |
| `home_penalties_conceded` | Integer (count) | Penalties conceded by the home team. Retained as a discipline/process indicator (see away_penalties_conceded). | LNR match statistics |
| `home_position` | Integer (1–14) | Home team's league position immediately before this round. NaN for round 30 (see away_position). | calculate_standings.py |
| `home_possession_opponent_22` | Float (%) | Share of match time the home team held possession inside the away team's 22m. | LNR match statistics |
| `home_possession_opponent_half` | Float (%) | Share of match time the home team held possession in the away team's half. | LNR match statistics |
| `home_possession_own_half` | Float (%) | Share of match time the home team held possession in its own half. | LNR match statistics |
| `home_red_cards` | Integer (count) | Red cards received by the home team. | LNR match statistics |
| `home_scrums_lost` | Integer (count) | Scrums lost by the home team on its own put-in. | LNR match statistics |
| `home_scrums_played` | Integer (count) | Scrums contested on the home team's own put-in. | LNR match statistics |
| `home_scrums_reset` | Integer (count) | Scrums reset (collapsed and re-set) on the home team's own put-in. | LNR match statistics |
| `home_scrums_won` | Integer (count) | Scrums won by the home team on its own put-in. | LNR match statistics |
| `home_tackles_made` | Integer (count) | Tackles completed by the home team. | LNR match statistics |
| `home_tackles_missed` | Integer (count) | Tackles missed by the home team. | LNR match statistics |
| `home_tackles_off_made` | Integer (count) | Offensive/dominant tackles made by the home team. | LNR match statistics |
| `home_team` | Categorical (string) | Home team name. | LNR match statistics |
| `home_territory` | Float (%) | Share of match time played in the away team's territory (home team's territorial dominance). | LNR match statistics |
| `home_travel_distance_km` | Float (km) | Straight-line (haversine) distance between the home team's registered home venue and the actual match venue. 0 for standard fixtures; non-zero for the 17 relocated matches and for semi-final/final rounds (neutral venue). | calculate_travel.py |
| `home_turnovers` | Integer (count) | Turnovers won by the home team. | LNR match statistics |
| `home_yellow_cards` | Integer (count) | Yellow cards received by the home team. | LNR match statistics |
| `humidity` | Integer (%) | Relative humidity at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `is_day` | Boolean (0/1) | 1 if kickoff occurred during daylight hours. | Open-Meteo Historical Weather API |
| `is_neutral_venue` | Boolean (0/1) | 1 only for semi-final and final matches (rounds 28–29), the only rounds where neither team plays at its own registered venue. | calculate_travel.py |
| `match_date` | Date (YYYY-MM-DD) | Match date. | LNR match statistics |
| `match_id` | Integer (unique identifier) | LNR's internal unique match identifier. Primary key for all merges in the pipeline. | LNR match statistics |
| `match_time` | Time (HH:MM) | Kickoff time. | LNR match statistics |
| `precipitation` | Float (mm) | Total precipitation at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `rain` | Float (mm) | Rain only (excludes snow) at kickoff. | Open-Meteo Historical Weather API |
| `result` | Categorical (home_win / draw / away_win) | Match outcome. Derived from home_score − away_score; the target variable for classification. | assemble_final_dataset.py |
| `round` | Integer (1–30) | Round number within the season. 1–26: regular season. 27: barrage. 28: semi-final. 29: final. 30: access/relegation match. | LNR match statistics |
| `score_diff` | Integer | home_score minus away_score. Retained as the only score-derived value in the feature matrix; raw scores, tries, bonus points and scored penalties are excluded as data leakage (see Methodology, data leakage exclusion). | assemble_final_dataset.py |
| `season` | Categorical (string, e.g. "2021-2022") | Top14 season. | LNR match statistics |
| `temperature` | Float (°C) | Air temperature at 2m height, at kickoff, at venue coordinates. | Open-Meteo Historical Weather API |
| `wind_speed` | Float (km/h) | Wind speed at 10m height, at kickoff. | Open-Meteo Historical Weather API |
