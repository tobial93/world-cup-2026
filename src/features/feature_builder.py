"""
Feature engineering for World Cup 2026 match predictions.
Computes Elo ratings, recent form, and head-to-head statistics.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

RAW_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"


def compute_elo_ratings(df: pd.DataFrame, k: int = 20, starting_elo: int = 1500) -> pd.DataFrame:
    """
    Computes running Elo ratings after each match.
    Returns DataFrame with columns: team, date, elo.
    """
    elo: dict = {}
    records = []

    for _, row in df.sort_values("date").iterrows():
        home = row["home_team"]
        away = row["away_team"]

        elo_home = elo.get(home, starting_elo)
        elo_away = elo.get(away, starting_elo)

        exp_home = 1 / (1 + 10 ** ((elo_away - elo_home) / 400))
        exp_away = 1 - exp_home

        if row["home_score"] > row["away_score"]:
            score_home, score_away = 1.0, 0.0
        elif row["home_score"] == row["away_score"]:
            score_home, score_away = 0.5, 0.5
        else:
            score_home, score_away = 0.0, 1.0

        elo[home] = elo_home + k * (score_home - exp_home)
        elo[away] = elo_away + k * (score_away - exp_away)

        records.append({"team": home, "date": row["date"], "elo": elo[home]})
        records.append({"team": away, "date": row["date"], "elo": elo[away]})

    return pd.DataFrame(records)


def get_team_elo(elo_df: pd.DataFrame, team: str, before_date: pd.Timestamp) -> float:
    """Returns the most recent Elo for a team before a given date."""
    prior = elo_df[(elo_df["team"] == team) & (elo_df["date"] < before_date)]
    if prior.empty:
        return 1500.0
    return float(prior.sort_values("date").iloc[-1]["elo"])


def compute_recent_form(
    df: pd.DataFrame, team: str, before_date: pd.Timestamp, n: int = 10
) -> dict:
    """
    Returns recent form stats: points-per-game, avg goals scored/conceded.
    Considers both home and away matches.
    """
    home = df[(df["home_team"] == team) & (df["date"] < before_date)].copy()
    home = home.rename(columns={"home_score": "gf", "away_score": "ga"})

    away = df[(df["away_team"] == team) & (df["date"] < before_date)].copy()
    away = away.rename(columns={"away_score": "gf", "home_score": "ga"})

    recent = pd.concat([home, away]).sort_values("date").tail(n)

    if recent.empty:
        return {"ppg": 1.0, "avg_gf": 1.0, "avg_ga": 1.0, "n_matches": 0}

    pts = recent.apply(
        lambda r: 3 if r["gf"] > r["ga"] else (1 if r["gf"] == r["ga"] else 0), axis=1
    )
    return {
        "ppg": float(pts.mean()),
        "avg_gf": float(recent["gf"].mean()),
        "avg_ga": float(recent["ga"].mean()),
        "n_matches": len(recent),
    }


def compute_head_to_head(
    df: pd.DataFrame,
    team1: str,
    team2: str,
    before_date: pd.Timestamp,
    n: int = 5,
) -> dict:
    """Returns head-to-head stats between two teams."""
    mask = (
        (
            (df["home_team"] == team1) & (df["away_team"] == team2)
            | (df["home_team"] == team2) & (df["away_team"] == team1)
        )
        & (df["date"] < before_date)
    )
    h2h = df[mask].tail(n)

    if h2h.empty:
        return {"t1_win_rate": 0.33, "t1_avg_gf": 1.0, "t2_avg_gf": 1.0, "n_h2h": 0}

    t1_wins = 0
    t1_goals, t2_goals = [], []

    for _, row in h2h.iterrows():
        if row["home_team"] == team1:
            gf, ga = row["home_score"], row["away_score"]
        else:
            gf, ga = row["away_score"], row["home_score"]
        t1_goals.append(gf)
        t2_goals.append(ga)
        if gf > ga:
            t1_wins += 1

    return {
        "t1_win_rate": t1_wins / len(h2h),
        "t1_avg_gf": float(np.mean(t1_goals)),
        "t2_avg_gf": float(np.mean(t2_goals)),
        "n_h2h": len(h2h),
    }


def build_match_features(
    df: pd.DataFrame,
    elo_df: pd.DataFrame,
    home_team: str,
    away_team: str,
    match_date: pd.Timestamp,
) -> dict:
    """Returns a flat feature dict for a single upcoming match."""
    home_elo = get_team_elo(elo_df, home_team, match_date)
    away_elo = get_team_elo(elo_df, away_team, match_date)
    home_form = compute_recent_form(df, home_team, match_date)
    away_form = compute_recent_form(df, away_team, match_date)
    h2h = compute_head_to_head(df, home_team, away_team, match_date)

    return {
        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_diff": home_elo - away_elo,
        "home_ppg": home_form["ppg"],
        "away_ppg": away_form["ppg"],
        "home_avg_gf": home_form["avg_gf"],
        "home_avg_ga": home_form["avg_ga"],
        "away_avg_gf": away_form["avg_gf"],
        "away_avg_ga": away_form["avg_ga"],
        "h2h_t1_win_rate": h2h["t1_win_rate"],
        "h2h_t1_avg_gf": h2h["t1_avg_gf"],
        "h2h_t2_avg_gf": h2h["t2_avg_gf"],
    }


def build_training_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds labeled feature matrix from all historical matches.
    Used for XGBoost training.
    """
    print("Computing Elo ratings for all matches...")
    elo_df = compute_elo_ratings(df)

    rows = []
    for _, row in df.iterrows():
        features = build_match_features(df, elo_df, row["home_team"], row["away_team"], row["date"])
        features["home_goals"] = row["home_score"]
        features["away_goals"] = row["away_score"]
        # 2 = home win, 1 = draw, 0 = away win
        if row["home_score"] > row["away_score"]:
            features["result"] = 2
        elif row["home_score"] == row["away_score"]:
            features["result"] = 1
        else:
            features["result"] = 0
        rows.append(features)

    print(f"Built {len(rows):,} training samples.")
    return pd.DataFrame(rows)
