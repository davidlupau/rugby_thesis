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

Tested with Python 3.13.3. Two things pip cannot install:

- Google Chrome, for the Selenium scrapers.
- On macOS, `brew install libomp`, for XGBoost and LightGBM.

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

A full rebuild also needs `data/processed/callup_review_queue.csv`, the
hand-reviewed call-up matches. The pipeline reads this file in stage 5 and
does not create it, and it is not in the repository (`data/processed/` is
ignored by git).

## Running the analysis

After the dataset is built, run these in order from the project root:

```
python -m src.analysis.build_rolling_features
python -m src.analysis.feature_sets
python -m src.analysis.leakage_guards
python -m src.analysis.final_evaluation
python -m src.analysis.tune_models
python -m src.analysis.ensembles
python -m src.analysis.final_results
python -m src.analysis.results_extras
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

Requests: the scrapers make one request at a time and wait between requests. The pause depends on the script, from 0.5 s (weather) to 2 s before each LNR page, plus extra waits for the Selenium pages to load (see "Data collection" below for the pause per script). These delays were my own choice.

User agent: the LNR round pages were requested with a research bot user agent. The LNR match statistics, player profiles and player minutes were most likely collected with browser like user agents (an inference, see "Data collection" below). Wikipedia was scraped with a browser like user agent, and the weather requests used the default python-requests user agent. This is a limitation. All LNR scrapers now read the research bot user agent from src/constants.py, but this change was made after the collection, only for reproducibility.

This is an academic project. It is not a product and it is not affiliated with LNR. The MIT licence of this repository applies to the code only, not to the LNR data, which remains the property of LNR.

## Data collection (August to September 2026)

There are no collection logs. The dates below come from the timestamps of the
files in data/processed.

Dates:
- LNR fixtures (round pages): 27 August 2026. The venues of 17 relocated
  matches were corrected on 13 September 2026.
- LNR match statistics: 27 to 28 August 2026.
- LNR player profiles: 27 August to 4 September 2026 (including retries).
- LNR player minutes: 30 August 2026.
- Wikipedia national squads: 6 September 2026.
- Weather: first run 28 August 2026, last run 13 September 2026, after the
  venue correction, so the relocated venues were used.
- International windows (data/reference/international_windows.csv): typed by
  hand on 2 September 2026. No script writes this file.

Requests: all requests were made one at a time. No request was made in
parallel. Pause per script (code defaults):
- Fixtures (scrape_matches_list.py): 2 s after each round page.
- Match statistics (scrape_lnr.py): 1 s before each of the 3 pages of a match
  (main page, compositions, statistics). Selenium then waits for the page to
  load (up to 10 s), and up to 2 s more.
- Player URLs (scrape_lnr_players.py, phase 1): 2 s before each page, 2 s after it loads.
- Player profiles (phase 2): 1.5 s before each page, 2 s after it loads, and
  1.5 s after each click on "show more seasons".
- Player minutes: 2 s before each page, 3 s after it loads.
- Wikipedia (scrape_wikipedia.py): 1.2 s.
- Weather (fetch_weather.py): 0.5 s.
The fixtures, the LNR main match pages, Wikipedia and Open-Meteo were
requested with plain HTTP requests. The compositions, statistics and player
pages were loaded with Selenium (headless Chrome).

User agents:
- The current code sends a research bot user agent for all LNR requests:
  "UniversityResearchBot/1.0 (BSc Thesis Project;
  david-patrick-philippe.lupau@iu-study.org)" (src/constants.py).
- Inference: the LNR match statistics, player profiles and player minutes were
  most likely collected on 27 to 30 August with browser like user agents. This
  is based on scripts/check_robots.py, which lists the user agents the
  scrapers used at the time of the robots.txt check, and on the old copy
  src/scrape_lnr_players.py (deleted since, still in commit 50b28b0), which
  contains a Chrome user agent. The
  collection happened before the first commit (20 September 2026), so git
  cannot confirm it.
- Wikipedia was scraped with a browser like user agent
  ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36").
- The weather requests used the default python-requests user agent.
- The scripts were updated after the collection.

robots.txt: checked on 19 and 20 September 2026 with scripts/check_robots.py,
against https://top14.lnr.fr/robots.txt and https://prod2.lnr.fr/robots.txt.
The check covers every LNR URL the scrapers request (4,282 URLs), and none is
blocked:
- https://top14.lnr.fr/calendrier-et-resultats/{season}/j{round} (130 round pages)
- https://top14.lnr.fr/feuille-de-match/... (940 match pages, plus 1,880
  compositions and statistics pages)
- https://top14.lnr.fr/joueur/... (1,107 player profiles)
- https://prod2.lnr.fr/joueur/... (225 player profiles)
Wikipedia and Open-Meteo were not part of this check.

Name bridge (Wikipedia names to LNR player_id):
- player_callups.csv has 6,202 call up rows with 2,262 distinct name spellings.
- 368 names were matched: 235 exact, 42 normalised (accents and punctuation
  removed), 36 first plus last name, 53 manual review, 2 manual entries
  (Lopeti Timani and Sonatane Takulua, whose LNR profile pages were removed).
  These 368 names are 359 distinct players, because some players appear under
  two spellings.
- 238 uncertain names (same surname, different first name) were reviewed by
  hand: 53 accepted, 185 rejected.
- The autumn windows (end of year internationals) contain matchday squads
  only, because Wikipedia has no squad page for them: 3,148 of the 6,202 rows.

Weather:
- Endpoint: https://archive-api.open-meteo.com/v1/archive (Open-Meteo
  Historical Weather API), with no models parameter, so Open-Meteo's default
  model selection applies.
- Hour: the kickoff hour rounded down (21:05 becomes 21:00). 524 of the 870
  kickoffs are not on the hour. Time zone: Europe/Paris.
- Coordinates: the stadium of the match (data/reference/venues.csv),
  including the corrected venues of relocated matches.
- 870 requests, one per match. 7 hourly variables were requested; 6 are used
  in the features (temperature, humidity, precipitation, wind speed, cloud
  cover, is_day). Rain is not used.

## Repository content

Tracked: the code, the reference files in data/reference, and the robots.txt copies and check script (docs and scripts folders). Generated locally and ignored by git: data/raw, data/processed, data/final.
