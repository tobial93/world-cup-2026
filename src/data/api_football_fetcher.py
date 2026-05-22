"""
Fetches team statistics and recent form from API-Football.
API docs: https://www.api-football.com/documentation-v3
Free plan: 100 requests/day
"""

import os
import time
import requests
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("API_FOOTBALL_KEY")
BASE_URL = "https://v3.football.api-sports.io"
HEADERS = {
    "x-rapidapi-host": "v3.football.api-sports.io",
    "x-rapidapi-key": API_KEY,
}

# World Cup 2026 competition ID on API-Football
WORLD_CUP_ID = 1

RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"


def _get(endpoint: str, params: dict) -> dict:
    """Generic GET request with basic error handling."""
    response = requests.get(f"{BASE_URL}/{endpoint}", headers=HEADERS, params=params)
    response.raise_for_status()
    data = response.json()

    if data.get("errors"):
        raise ValueError(f"API error: {data['errors']}")

    # Respect rate limits: free plan = 10 requests/minute
    time.sleep(6)
    return data


def get_team_statistics(team_id: int, league_id: int, season: int) -> dict:
    """Fetches statistics for a specific team in a given league and season."""
    data = _get("teams/statistics", {
        "team": team_id,
        "league": league_id,
        "season": season,
    })
    return data.get("response", {})


def get_team_last_matches(team_id: int, n: int = 10) -> pd.DataFrame:
    """Fetches the last N fixtures for a team to calculate recent form."""
    data = _get("fixtures", {
        "team": team_id,
        "last": n,
    })
    fixtures = data.get("response", [])

    rows = []
    for match in fixtures:
        rows.append({
            "date": match["fixture"]["date"],
            "home_team": match["teams"]["home"]["name"],
            "away_team": match["teams"]["away"]["name"],
            "home_goals": match["goals"]["home"],
            "away_goals": match["goals"]["away"],
            "home_winner": match["teams"]["home"]["winner"],
        })

    return pd.DataFrame(rows)


def get_fifa_ranking_teams() -> pd.DataFrame:
    """
    Fetches current FIFA World ranking via API-Football.
    Note: rankings update monthly.
    """
    data = _get("standings", {"league": WORLD_CUP_ID, "season": 2026})
    standings = data.get("response", [])
    print(f"Retrieved {len(standings)} ranking entries")
    return pd.DataFrame(standings)


if __name__ == "__main__":
    print("API-Football fetcher ready.")
    print(f"API key loaded: {'Yes' if API_KEY else 'No - check your .env file'}")
