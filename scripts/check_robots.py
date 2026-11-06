#!/usr/bin/env python3
"""
Check every URL the scraping pipeline (src/collection/) actually requests
against the robots.txt of top14.lnr.fr, and the player URLs served from
prod2.lnr.fr against that host's own robots.txt. Saves a dated copy of both
files as evidence.

This script does NOT modify any scraper code and does NOT modify any data
file — it only reads data/processed/ and data/reference/ CSVs that the real
pipeline already produced/consumes, and writes two dated robots.txt
snapshots to docs/.

Requires: pip install protego (not in requirements.txt: only this script
uses it)
(urllib.robotparser is deliberately NOT used — it does not understand the
'*' wildcards LNR's robots.txt uses in paths like '/face-a-face/*' or
'/recherche?q=*'.)
"""

import difflib
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests
from protego import Protego

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))
from constants import SEASONS, SCRAPING_CONFIG  # noqa: E402

ROBOTS_URL = "https://top14.lnr.fr/robots.txt"
ROBOTS_URL_PROD2 = "https://prod2.lnr.fr/robots.txt"

# The three user-agent strings actually used to make HTTP/Selenium requests
# in src/collection/. They are NOT the same string:
#   - constants.py declares an honest research-bot UA, but only
#     scrape_matches_list.py (round pages) actually sends it.
#   - scrape_lnr.py (match/compositions/statistics pages) and
#     scrape_lnr_players.py (player URL collection + player profiles) each
#     hardcode their own Chrome-spoofing UA instead, ignoring constants.py.
UA_ROUND_PAGES = SCRAPING_CONFIG["user_agent"]
UA_SCRAPE_LNR = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
UA_SCRAPE_LNR_PLAYERS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# Delays actually used in the code (time.sleep calls), by script:
DELAYS = {
    "scrape_matches_list.py (rate_limit_seconds, between round pages)":
        SCRAPING_CONFIG["rate_limit_seconds"],
    "scrape_lnr.py (scrape_lnr() default 'delay' param, "
    "applied before EACH of: main page / compositions / statistics)": 1.0,
    "scrape_lnr_players.py phase1_collect_urls() default delay "
    "(player-URL collection off statistics pages)": 2.0,
    "scrape_lnr_players.py phase2_scrape_profiles() default delay "
    "(player profile pages, + a further 2.0s extra_wait after load)": 1.5,
}

CONTROL_URLS = [
    "https://top14.lnr.fr/face-a-face/test",
    "https://top14.lnr.fr/recherche?q=test",
    "https://top14.lnr.fr/connexion",
]


def download_robots_txt(url: str = ROBOTS_URL, user_agent: str = UA_ROUND_PAGES) -> str:
    """Fetch a robots.txt and return its text; raises on an HTTP error."""
    headers = {"User-Agent": user_agent}
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.text


def save_dated_copy(content: str, prefix: str = "robots_lnr") -> Path:
    """Write content to docs/<prefix>_<today>.txt and return that path."""
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    today = date.today().isoformat()
    out_path = docs_dir / f"{prefix}_{today}.txt"
    out_path.write_text(content, encoding="utf-8")
    return out_path


def load_dataset(folder: str, filename: str) -> pd.DataFrame:
    """Read data/<folder>/<filename>; raises FileNotFoundError if it is missing."""
    path = PROJECT_ROOT / "data" / folder / filename
    if not path.exists():
        raise FileNotFoundError(f"Required data file not found: {path}")
    return pd.read_csv(path)


def build_round_page_urls() -> list:
    """
    Same construction as scrape_matches_for_round() in
    src/collection/scrape_matches_list.py (line: f"https://top14.lnr.fr/
    calendrier-et-resultats/{season}/j{round_num}"), for every season in
    constants.SEASONS and round_num 1..26 (regular season only — playoff
    round pages are never fetched this way; playoff matches come from the
    static data/reference/playoffs.csv instead, see build_match_base_urls()).
    """
    return [
        f"https://top14.lnr.fr/calendrier-et-resultats/{season}/j{round_num}"
        for season in SEASONS
        for round_num in range(1, 27)
    ]


def build_match_base_urls() -> list:
    """
    The 'url' column of data/processed/matches_list.csv — the real file the
    pipeline builds by combining scraped regular-season round pages with the
    static data/reference/playoffs.csv. This is exactly the base_url the
    scrapers use (see scrape_lnr.scrape_one_match: get_soup(session,
    base_url, delay) for the main page).
    """
    df = load_dataset("processed", "matches_list.csv")
    urls = df["url"].dropna().astype(str).tolist()
    return urls


def build_page_url(base_url: str, page: str) -> str:
    """Mirrors build_page_url() in src/collection/scrape_lnr.py exactly."""
    return f"{base_url.rstrip('/')}/{page}"


def build_player_profile_urls() -> tuple:
    """
    The 'player_url' column of data/processed/player_urls.csv — the real
    file scrape_lnr.py / scrape_lnr_players.py build from player links found
    on compositions/statistics pages, and which phase2_scrape_profiles()
    then requests verbatim via driver.get(url).

    Returns (top14_urls, prod2_urls, other_urls) since this file mixes two
    different hosts (see utils.extract_player_id docstring: "LNR serves the
    same player from multiple domains (e.g. prod2.lnr.fr and top14.lnr.fr)
    with the same numeric ID").
    """
    df = load_dataset("processed", "player_urls.csv")
    urls = df["player_url"].dropna().astype(str).tolist()
    top14 = [u for u in urls if u.startswith("https://top14.lnr.fr/")]
    prod2 = [u for u in urls if u.startswith("https://prod2.lnr.fr/")]
    other = [u for u in urls if u not in top14 and u not in prod2]
    return top14, prod2, other


def check_urls(robots: Protego, urls: list, user_agent: str) -> list:
    """The URLs in urls that robots does not allow for user_agent."""
    return [u for u in urls if not robots.can_fetch(u, user_agent)]


def main() -> int:
    """Run every check. Returns exit code 0 if nothing is blocked, 1 otherwise."""
    print(f"Fetching {ROBOTS_URL} with User-Agent: {UA_ROUND_PAGES!r}")
    content = download_robots_txt()
    saved_path = save_dated_copy(content)
    download_date = datetime.now(timezone.utc).date().isoformat()
    print(f"Saved robots.txt to {saved_path.relative_to(PROJECT_ROOT)}")
    print(f"Download date (UTC): {download_date}\n")

    print("robots.txt content:")
    print("-" * 70)
    print(content)
    print("-" * 70)

    robots = Protego.parse(content)

    # --- Step 4: sanity-check the parser on known-disallowed control URLs ---
    print("\n=== Control URL check (must all be BLOCKED) ===")
    control_ok = True
    for url in CONTROL_URLS:
        allowed = robots.can_fetch(url, UA_ROUND_PAGES)
        status = "ALLOWED (unexpected!)" if allowed else "blocked (expected)"
        print(f"  {url} -> {status}")
        if allowed:
            control_ok = False
    assert not any(
        robots.can_fetch(u, UA_ROUND_PAGES) for u in CONTROL_URLS
    ), "Protego parser sanity check FAILED: a known-disallowed control URL was reported as allowed"
    print("Control check PASSED — parser correctly blocks all 3 control URLs.")

    # --- Step 5: build the real URL universe from real data files ---
    round_pages = build_round_page_urls()
    match_bases = build_match_base_urls()
    match_compositions = [build_page_url(u, "compositions") for u in match_bases]
    match_statistics = [build_page_url(u, "statistiques-du-match") for u in match_bases]
    player_top14, player_prod2, player_other = build_player_profile_urls()

    page_types = [
        ("Round pages (calendrier-et-resultats)", round_pages, UA_ROUND_PAGES),
        ("Match main pages (feuille-de-match)", match_bases, UA_SCRAPE_LNR),
        ("Match compositions pages", match_compositions, UA_SCRAPE_LNR),
        ("Match statistiques-du-match pages", match_statistics, UA_SCRAPE_LNR),
        ("Player profile pages (top14.lnr.fr)", player_top14, UA_SCRAPE_LNR_PLAYERS),
        ("Player profile pages (prod2.lnr.fr — DIFFERENT HOST, see note below)",
         player_prod2, UA_SCRAPE_LNR_PLAYERS),
    ]
    if player_other:
        page_types.append(("Player profile pages (unrecognised domain!)", player_other, UA_SCRAPE_LNR_PLAYERS))

    # --- Step 6: test every URL with can_fetch ---
    print("\n=== Per-page-type results ===")
    total = 0
    total_blocked = 0
    all_blocked = []
    for label, urls, ua in page_types:
        blocked = check_urls(robots, urls, ua)
        total += len(urls)
        total_blocked += len(blocked)
        all_blocked.extend((label, u) for u in blocked)
        print(f"  {label}: {len(urls)} URLs, {len(blocked)} blocked")

    print(f"\nTOTAL URLs checked: {total}")
    print(f"TOTAL blocked: {total_blocked}")
    if all_blocked:
        print("\nFirst 20 blocked URLs:")
        for label, u in all_blocked[:20]:
            print(f"  [{label}] {u}")
    else:
        print("No blocked URLs found among the checked page types.")

    # --- Step 7: Crawl-delay ---
    print("\n=== Crawl-delay ===")
    for ua in {UA_ROUND_PAGES, UA_SCRAPE_LNR, UA_SCRAPE_LNR_PLAYERS, "*"}:
        cd = robots.crawl_delay(ua)
        print(f"  crawl_delay for UA {ua!r}: {cd}")

    # --- Report page types NOT covered / caveats, per task instructions ---
    print("\n=== Caveats / gaps (do not hide) ===")
    if player_prod2:
        print(f"  - {len(player_prod2)} player profile URLs point to prod2.lnr.fr, "
              f"a DIFFERENT HOST from top14.lnr.fr. robots.txt is host-specific: "
              f"top14.lnr.fr/robots.txt does not legally govern requests to "
              f"prod2.lnr.fr. These were checked against top14.lnr.fr's rules "
              f"for information only — prod2.lnr.fr's own robots.txt was NOT "
              f"fetched or checked by this script.")
    if player_other:
        print(f"  - {len(player_other)} player profile URLs did not match either "
              f"known LNR domain and were checked anyway; inspect manually.")
    print("  - /classement (standings) pages are referenced only in a code "
          "comment (src/processing/calculate_standings.py) for manual "
          "spot-checking; no scraper in src/collection/ requests them "
          "programmatically, so they are NOT included in this check.")
    print("  - Three different User-Agent strings are used across the pipeline "
          "(see printed UAs above / summary below); robots.txt here only "
          "defines a 'User-agent: *' group, so all three are treated "
          "identically by this robots.txt, but this is still a real "
          "inconsistency in the codebase worth noting.")

    print("\n=== User agents used by the pipeline ===")
    print(f"  scrape_matches_list.py : {UA_ROUND_PAGES!r}")
    print(f"  scrape_lnr.py          : {UA_SCRAPE_LNR!r}")
    print(f"  scrape_lnr_players.py  : {UA_SCRAPE_LNR_PLAYERS!r}")

    print("\n=== Delays used by the pipeline ===")
    for k, v in DELAYS.items():
        print(f"  {k}: {v}s")

    # --- Extra check: prod2.lnr.fr has its own robots.txt (different host
    # from top14.lnr.fr) — check the 225 player-profile URLs actually served
    # from prod2.lnr.fr against IT, not against top14.lnr.fr's file, using
    # the user agent scrape_lnr_players.py's Selenium driver really sends
    # for player profile pages. ---
    print("\n" + "=" * 70)
    print("=== prod2.lnr.fr robots.txt check (separate host from top14.lnr.fr) ===")
    print("=" * 70)
    print(f"Fetching {ROBOTS_URL_PROD2} with User-Agent: {UA_SCRAPE_LNR_PLAYERS!r}")
    prod2_content = download_robots_txt(ROBOTS_URL_PROD2, UA_SCRAPE_LNR_PLAYERS)
    prod2_saved_path = save_dated_copy(prod2_content, "robots_prod2_lnr")
    print(f"Saved robots.txt to {prod2_saved_path.relative_to(PROJECT_ROOT)}\n")

    print("robots.txt content:")
    print("-" * 70)
    print(prod2_content)
    print("-" * 70)

    prod2_robots = Protego.parse(prod2_content)
    prod2_blocked = check_urls(prod2_robots, player_prod2, UA_SCRAPE_LNR_PLAYERS)
    print(f"\nplayer profile URLs on prod2.lnr.fr checked: {len(player_prod2)}")
    print(f"blocked: {len(prod2_blocked)}")
    if prod2_blocked:
        print("First 20 blocked URLs:")
        for u in prod2_blocked[:20]:
            print(f"  {u}")
    else:
        print("No blocked URLs.")

    print("\nCrawl-delay (prod2.lnr.fr):")
    for ua in {UA_ROUND_PAGES, UA_SCRAPE_LNR, UA_SCRAPE_LNR_PLAYERS, "*"}:
        cd = prod2_robots.crawl_delay(ua)
        print(f"  crawl_delay for UA {ua!r}: {cd}")

    same_as_top14 = prod2_content == content
    print(f"\nprod2.lnr.fr robots.txt identical to top14.lnr.fr robots.txt: {same_as_top14}")
    if not same_as_top14:
        diff = difflib.unified_diff(
            content.splitlines(keepends=True),
            prod2_content.splitlines(keepends=True),
            fromfile="robots_lnr (top14.lnr.fr)",
            tofile="robots_prod2_lnr (prod2.lnr.fr)",
        )
        print("Diff (top14.lnr.fr -> prod2.lnr.fr):")
        print("".join(diff))

    return 0 if (control_ok and total_blocked == 0 and len(prod2_blocked) == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
