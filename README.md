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

## Data sourcing and legal notes

Match and player statistics come from the public website of the Ligue Nationale de Rugby (top14.lnr.fr). Some player profiles are on prod2.lnr.fr. Only public pages were used, with no login. International call-up windows come from Wikipedia (licence CC BY SA). Weather data comes from the Open-Meteo API (licence CC BY 4.0, https://open-meteo.com/). The European cup dates were compiled manually from public sources.

The LNR terms of use claim rights on the content of the site and limit reproduction to personal use. I contacted LNR by email on 27 December 2025 and again on 17 January 2026 (with a message through the contact form), and gave a deadline of 27 January 2026. I did not receive any answer. I then collected the data from public pages only, for non commercial academic work. The use was not explicitly authorised by LNR.

The scraped LNR data is not stored in this repository and is not redistributed. Only the reference files that I built myself are tracked in data/reference. Anyone who runs build_dataset.py collects the data directly from the source and must respect the LNR terms of use and robots.txt.

Robots.txt: the files of top14.lnr.fr and prod2.lnr.fr were downloaded on 19 and 20 September 2026 (copies in the docs folder). Both contain the same rules. None of the 4,282 URLs requested by the pipeline is disallowed (see scripts/check_robots.py). This check was done after the data collection, so it shows the rules as they are today. The same rules were already noted in January 2026. The site has no Crawl-delay rule.

Requests: the scrapers wait between 1 and 2 seconds between requests. This delay was my own choice.

User agent: most of the data (match pages, statistics pages and player profiles) was collected with standard browser user agent strings. Only the round pages were requested with a research bot user agent. This is a limitation. All scrapers now read the user agent from src/constants.py, but this change was made after the collection, only for reproducibility.

This is an academic project. It is not a product and it is not affiliated with LNR. The MIT licence of this repository applies to the code only, not to the LNR data, which remains the property of LNR.

## Repository content

Tracked: the code, the reference files in data/reference, and the robots.txt copies and check script (docs and scripts folders). Generated locally and ignored by git: data/raw, data/processed, data/final.
