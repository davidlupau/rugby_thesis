"""
Shared constants: seasons, scraping settings, the evaluation folds and final
split, the feature sets, the tuning search spaces and the verified row counts
the tests check against.
"""


# List of weather variables
WEATHER_PARAM = [
    "temperature_2m",           # Temperature at 2 meters (°C)
    "relativehumidity_2m",      # Relative humidity (%)
    "precipitation",            # Precipitation (mm)
    "rain",                     # Rain only (mm)
    "windspeed_10m",           # Wind speed at 10m (km/h)
    "cloudcover",              # Cloud cover (%)
    "is_day"                 # Is day or night
]

# Scraping configuration
SCRAPING_CONFIG = {
    'rate_limit_seconds': 2,  # Wait 2 seconds between requests (be respectful!)
    'max_retries': 3,  # currently not used by any script; retries are done by src/collection/retry_scraping.py
    'timeout': 10,
    'user_agent': 'UniversityResearchBot/1.0 (BSc Thesis Project; david-patrick-philippe.lupau@iu-study.org)'
}

# List of seasons
SEASONS = [
    "2021-2022",
    "2022-2023",
    "2023-2024",
    "2024-2025",
    "2025-2026"
]

# Translations of terms from LNR website
TRANSLATIONS = {
}

# Shared random seed for every model that has genuine randomness (future
# ensembles). logreg's default lbfgs solver is deterministic for this
# problem, so this has near-zero practical effect there -- kept anyway for
# reproducibility and to establish the pattern before the randomized
# models (random forests etc.) that actually need it.
RANDOM_STATE = 42

# Expanding-window evaluation folds (src/analysis/tune_models.py, ensembles.py):
# train on every season strictly before the validation season, one
# validation season per fold, moving forward one season at a time. These
# folds only ever validate on the 4 training seasons -- 2025-2026 is the
# held-out test season of FINAL_SPLIT below and is never named in any fold.
EXPANDING_WINDOW_FOLDS = [
    {"train_seasons": ["2021-2022"], "validation_season": "2022-2023"},
    {"train_seasons": ["2021-2022", "2022-2023"], "validation_season": "2023-2024"},
    {"train_seasons": ["2021-2022", "2022-2023", "2023-2024"], "validation_season": "2024-2025"},
]

# Hyperparameter tuning (src/analysis/tune_models.py). Random search on
# the 4 training seasons only, validated with EXPANDING_WINDOW_FOLDS above
# -- the 2025-2026 test season is never used to choose a setting.
#
# TUNING_N_DRAWS random settings per model; the SAME list of settings is
# tried on feature sets A, B and C (drawn once per model from
# TUNING_RANDOM_STATE). The winner per model and set is the setting with
# the best MEAN TUNING_SELECTION_METRIC over the 3 validation seasons.
# Allowed: "log_loss" (lower is better), "roc_auc", "kappa" (higher is
# better). Accuracy is refused on purpose.
TUNING_N_DRAWS = 60
TUNING_SELECTION_METRIC = "log_loss"
TUNING_RANDOM_STATE = RANDOM_STATE

# Search spaces, one entry per hyperparameter:
#   ("fixed", value)            -- always this value
#   ("choice", [v1, v2, ...])   -- one of the listed values, equal chance
#   ("int", low, high)          -- whole number, low and high included
#   ("uniform", low, high)      -- real number, equal chance on [low, high]
#   ("log_uniform", low, high)  -- real number, equal chance on log scale
# LightGBM's num_leaves is not searched: it is set to 2**max_depth - 1
# (the most leaves a tree of that depth can have), see
# train_models.tuned_model. Logreg's StandardScaler stays in its pipeline.
TUNING_SEARCH_SPACES = {
    "random_forest": {
        "n_estimators": ("fixed", 500),
        "max_depth": ("choice", [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, None]),
        "min_samples_leaf": ("int", 1, 20),
        "max_features": ("choice", ["sqrt", "log2", 0.3, 0.5]),
    },
    "xgboost": {
        "n_estimators": ("fixed", 300),
        "learning_rate": ("log_uniform", 0.01, 0.3),
        "max_depth": ("int", 2, 6),
        "subsample": ("uniform", 0.5, 1.0),
        "reg_lambda": ("log_uniform", 0.1, 20),
    },
    "lightgbm": {
        "n_estimators": ("fixed", 300),
        "learning_rate": ("log_uniform", 0.01, 0.3),
        "max_depth": ("int", 2, 6),
        "subsample": ("uniform", 0.5, 1.0),
        "subsample_freq": ("fixed", 1),
        "reg_lambda": ("log_uniform", 0.1, 20),
        "min_child_samples": ("int", 5, 40),
    },
    "logreg": {
        "C": ("log_uniform", 0.001, 100),
    },
}

# Ensembles (src/analysis/ensembles.py). The base models use their tuned
# settings from results/tables/best_params.json for the same feature set
# -- no new tuning. Voting = plain average of the base models' P(home
# win). Stacking = a logistic regression (StandardScaler inside the
# pipeline, C = STACKING_META_C) trained on the base models'
# out-of-sample probabilities from EXPANDING_WINDOW_FOLDS (validation
# seasons 2022-23 to 2024-25 only; 2021-22 has no earlier season to
# train on).
ENSEMBLE_BASE_MODELS = ["random_forest", "xgboost", "lightgbm", "logreg"]
STACKING_META_C = 1.0

# Paired bootstrap on the test season (src/analysis/final_results.py):
# both models of a comparison are scored on the SAME resamples (the same
# N_BOOTSTRAP resamples and seed as final_evaluation.bootstrap_intervals),
# and the difference model_1 - model_2 is taken on each resample.
PAIRED_BOOTSTRAP_METRICS = ["roc_auc", "log_loss"]

# Final train/test split (src/analysis/final_evaluation.py run_final_split):
# split by SEASON, never at random -- train on the 4 earlier seasons, test
# on the most recent one, 2025-2026. Before load_features() drops the
# no-history matches (see DROPPED_MATCH_REASONS): train 688 matches (15
# draws), test 182 (3 draws, 130 home wins).
FINAL_SPLIT = {
    "train_seasons": ["2021-2022", "2022-2023", "2023-2024", "2024-2025"],
    "test_season": "2025-2026",
}

# Modelling rows of FINAL_SPLIT AFTER load_features() drops every match
# with an empty feature (39 matches: 32 train, 7 test). Same for sets A, B
# and C. Train: 656 matches, 14 draws, 495 home wins (75.5%). Test: 175
# matches, 3 draws, 127 home wins (72.6%) -- so the always-home-win
# baseline's test accuracy is 127/175.
N_TRAIN_MATCHES = 656
N_TRAIN_DRAWS = 14
N_TRAIN_HOME_WINS = 495
N_TEST_MATCHES = 175
N_TEST_DRAWS = 3
N_TEST_HOME_WINS = 127

# Reason written to data/final/dropped_first_matches.csv for a match that
# load_features() drops but that is NOT a first-of-season match (both
# teams had already played that season, yet an empty feature remains).
# Every such match needs an entry here -- feature_sets.py refuses to write
# the record otherwise, so a new gap forces an explicit decision.
FIRST_MATCH_REASON = "first match of season"
DROPPED_MATCH_REASONS = {
    # Montpellier's only earlier 2022-23 match (match_id 6, R1 at La
    # Rochelle) has 0 scrums played in the source, so its scrum rates are
    # 0/0 = empty, and a 1-match window has nothing else to average.
    13: "no valid previous match: 0 scrums played in the team's only earlier match",
}

# Sensitivity switch, OFF by default. When True, load_features()
# (src/analysis/feature_sets.py) drops the 18 draw rows from the modelling
# rows -- AFTER the rolling features were built (top14_features.csv), so
# every team's match history, and so every roll_ value, is unchanged.
# Only meant for one footnote rerun of the best model without draws; the
# main results always use False (draws kept, target 0).
EXCLUDE_DRAWS_FROM_TARGET = False

# Rolling-feature window size, used by src/analysis/build_rolling_features.py.
# Same shape as calculate_standings.py's FORM_WINDOW (last up to N matches,
# strictly before the match, same season only) but intentionally a separate
# constant -- not shared/refactored with FORM_WINDOW, which stays local to
# calculate_standings.py.
ROLLING_WINDOW = 5

# The 25 rolling-stat suffixes, matching build_rolling_features.py's actual
# output column names (home_roll_<stat> / away_roll_<stat> in
# top14_features.csv) -- NOT independently re-derived here, since
# build_rolling_features.py stays untouched: FEATURES_A below is generated
# from this single list rather than retyped, and a guard test in
# src/analysis/feature_sets.py confirms every resulting name actually
# exists in top14_features.csv, keeping this list honest against the
# rolling module without importing from it.
#
# One name is non-obvious: the rolling module's internal source column is
# called "win" (1 = this team won), but its OUTPUT column is
# "roll_win_rate", not "roll_win" -- confirmed against the real file. Listed
# here as "win_rate" for that reason.
ROLL_STATS = [
    "territory", "possession_own_half", "possession_opponent_half",
    "possession_opponent_22", "lineouts_opponents_won", "knockons",
    "penalties_conceded", "yellow_cards", "red_cards", "tackles_made",
    "tackles_off_made", "kicks", "passes", "line_breaks", "offloads",
    "turnovers", "tries", "points_scored", "points_conceded",
    "scrum_win_rate", "scrum_reset_rate", "lineout_win_rate",
    "tackle_success_rate", "margin", "win_rate",
]

# Feature set A -- "team performance": rolling stats (both sides), form,
# league position. Nothing here describes the match being predicted --
# every column is about what each team did/was BEFORE this match.
FEATURES_A = (
    [f"home_roll_{stat}" for stat in ROLL_STATS]
    + [f"away_roll_{stat}" for stat in ROLL_STATS]
    + ["home_form", "away_form", "home_position", "away_position"]
)

# Feature set B -- A + context: fixture congestion, travel, league stakes,
# venue, weather, playoff flag. Known before kickoff, describes the
# circumstances of the match, not the match's own outcome.
FEATURES_B = FEATURES_A + [
    "home_euro_congestion", "away_euro_congestion",
    "home_travel_distance_km", "away_travel_distance_km",
    "home_has_stakes", "away_has_stakes",
    "is_neutral_venue",
    "temperature", "humidity", "wind_speed", "precipitation",
    "cloud_cover", "is_day",
    "is_playoff",
]

# Feature set C -- B + absence: the international call-up absence
# coefficient, the thesis's core novel feature.
FEATURES_C = FEATURES_B + ["home_absence_coefficient", "away_absence_coefficient"]

# Raw per-match statistic names (the 23 NOT folded into score_diff/tries,
# which are excluded by name below instead) -- these describe the match
# being predicted, so they are never a feature, only ever rolled into
# FEATURES_A's roll_ averages of PREVIOUS matches.
_RAW_STAT_NAMES = [
    "kicks", "knockons", "line_breaks", "lineouts_opponents_won",
    "lineouts_own_won", "lineouts_played", "offloads", "passes",
    "penalties_conceded", "possession_opponent_22",
    "possession_opponent_half", "possession_own_half", "red_cards",
    "scrums_lost", "scrums_played", "scrums_reset", "scrums_won",
    "tackles_made", "tackles_missed", "tackles_off_made", "territory",
    "turnovers", "yellow_cards",
]

# Every column of top14_features.csv that is NOT in FEATURES_C: match
# identifiers/dates, the target-adjacent columns (result, score_diff,
# scores, tries), rain, and every home_/away_ raw match statistic (the
# current match's own numbers, never a feature of that same match -- see
# FEATURES_A's roll_ columns for the leakage-safe version of these).
# Confirmed (2026-10): set(FEATURES_C) | set(FEATURES_EXCLUDED) is exactly
# the 130 columns of top14_features.csv, with no overlap and nothing left
# over.
FEATURES_EXCLUDED = (
    [
        "match_id", "match_date", "match_time", "season", "round",
        "home_team", "away_team",
        "result", "score_diff",
        "home_score", "away_score", "home_tries", "away_tries",
        "rain",
    ]
    + [f"home_{stat}" for stat in _RAW_STAT_NAMES]
    + [f"away_{stat}" for stat in _RAW_STAT_NAMES]
)

# Match_ids individually verified (by a human, against the live site) to
# have no stats published at all. This is NOT inferred from season/round
# proximity — a match sitting inside a range where other matches are dead
# is not evidence about that specific match. Some 2022-2023 R10-R18 matches
# (e.g. 67, 69, 70) were previously mislabeled this way and turned out to
# have complete stats; they were just failing on scraper timeouts.
CONFIRMED_DEAD_MATCH_IDS = {9922, 11057, 11795, 11796, 11797, 11798, 11800}


def is_confirmed_dead(match_id) -> bool:
    """
    True only for match_ids individually pre-verified as having no stats.

    This is a legacy/backfill check for incomplete-tracking rows saved
    before scrape_lnr.py could detect "verified empty" directly from a
    live page load (see verified_empty in scrape_lnr.scrape_one_match). It must never be
    used to infer status from season, round, or any other match's outcome —
    only from an individual match's own verified result.
    """
    try:
        return int(match_id) in CONFIRMED_DEAD_MATCH_IDS
    except (TypeError, ValueError):
        return False