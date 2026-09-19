# Top 14 Rugby Thesis

BSc thesis project studying the impact of contextual factors (travel, weather,
international call-up absences, fixture congestion, league stakes) on Top 14
rugby match outcomes, 2021-2022 through 2025-2026.

**Status:** data pipeline built and verified; topic pending professor
validation before the ML analysis stage begins.

## Setup

```
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

(Any environment manager works — conda, pyenv, etc. — as long as the
packages in `requirements.txt` end up installed.)

## Running the pipeline

```
python build_dataset.py
```

This scrapes and rebuilds everything from scratch (LNR match/player data,
Wikipedia international call-up windows, Open-Meteo weather) and writes the
final modeling table to `data/final/top14_complete.csv`. It's long-running
and network-heavy — expect it to take a while, and don't interrupt it
mid-run since later stages depend on files written by earlier ones.

To rerun just the final merge step (once `data/processed/` is already
populated), use:

```
python assemble_final_dataset.py
```

## Output

`data/final/top14_complete.csv` — one row per match, with match statistics,
weather, travel distance, European Cup fixture congestion, league form/
position/stakes, and international-absence features. See the module
docstrings in `build_dataset.py` and `assemble_final_dataset.py` for the
full column-by-column detail.
