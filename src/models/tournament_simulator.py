"""
Monte Carlo simulation of the FIFA World Cup 2026.
Simulates group stage, selects 32 qualifiers, then runs the knockout bracket.
"""
import pandas as pd
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple

from src.models.poisson_model import PoissonModel


# ------------------------------------------------------------------
# Group stage
# ------------------------------------------------------------------

def simulate_group_stage(
    fixtures: pd.DataFrame, model: PoissonModel, neutral: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Simulates all group matches once and returns standings per group.
    Standings are sorted by pts → gd → gf (simplified tiebreak).
    """
    groups = sorted(fixtures["group"].unique())
    standings: Dict[str, pd.DataFrame] = {}

    for group in groups:
        group_matches = fixtures[fixtures["group"] == group]
        teams = sorted(
            set(group_matches["home_team"].tolist() + group_matches["away_team"].tolist())
        )
        table = {
            t: {"pts": 0, "gf": 0, "ga": 0, "w": 0, "d": 0, "l": 0} for t in teams
        }

        for _, match in group_matches.iterrows():
            home, away = match["home_team"], match["away_team"]
            hg, ag = model.sample_score(home, away, neutral=neutral)

            table[home]["gf"] += hg
            table[home]["ga"] += ag
            table[away]["gf"] += ag
            table[away]["ga"] += hg

            if hg > ag:
                table[home]["pts"] += 3
                table[home]["w"] += 1
                table[away]["l"] += 1
            elif hg == ag:
                table[home]["pts"] += 1
                table[home]["d"] += 1
                table[away]["pts"] += 1
                table[away]["d"] += 1
            else:
                table[away]["pts"] += 3
                table[away]["w"] += 1
                table[home]["l"] += 1

        df = pd.DataFrame(table).T
        df.index.name = "team"
        df = df.reset_index()
        df["gd"] = df["gf"] - df["ga"]
        df = df.sort_values(
            ["pts", "gd", "gf"], ascending=[False, False, False]
        ).reset_index(drop=True)
        df["rank"] = df.index + 1
        df["group"] = group
        standings[group] = df

    return standings


def get_qualified_teams(
    standings: Dict[str, pd.DataFrame]
) -> Dict[str, object]:
    """
    Selects the 32 teams that advance:
      • 12 group winners + 12 runners-up = 24
      • 8 best third-place teams = 8
    Returns dict with keys 'winners', 'runners_up', 'best_third'.
    """
    winners: Dict[str, str] = {}
    runners_up: Dict[str, str] = {}
    third_place_rows = []

    for group, table in standings.items():
        winners[group] = table.iloc[0]["team"]
        runners_up[group] = table.iloc[1]["team"]
        row = table.iloc[2].copy()
        third_place_rows.append(row)

    third_df = pd.DataFrame(third_place_rows)
    third_df = third_df.sort_values(
        ["pts", "gd", "gf"], ascending=[False, False, False]
    )
    best_third = third_df.head(8)["team"].tolist()

    return {"winners": winners, "runners_up": runners_up, "best_third": best_third}


# ------------------------------------------------------------------
# Knockout stage
# ------------------------------------------------------------------

def build_r32_bracket(
    qualified: Dict[str, object]
) -> List[Tuple[str, str]]:
    """
    Builds the Round-of-32 matchups.
    Simplified rule: W(A) vs R(B), W(B) vs R(A), W(C) vs R(D), ...
    then 3rd-place teams fill remaining slots.
    """
    winners: Dict[str, str] = qualified["winners"]
    runners_up: Dict[str, str] = qualified["runners_up"]
    best_third: List[str] = qualified["best_third"]

    groups = sorted(winners.keys())
    bracket: List[Tuple[str, str]] = []

    # Cross-pair consecutive groups (A↔B, C↔D, ...)
    for i in range(0, len(groups) - 1, 2):
        g1, g2 = groups[i], groups[i + 1]
        bracket.append((winners[g1], runners_up[g2]))
        bracket.append((winners[g2], runners_up[g1]))

    # Fill remaining slots with best 3rd-place teams
    remaining = 16 - len(bracket)
    third_pairs = list(zip(best_third[::2], best_third[1::2]))
    bracket.extend(third_pairs[:remaining])

    return bracket[:16]


def simulate_ko_match(team1: str, team2: str, model: PoissonModel) -> str:
    """
    Simulates a knockout match. Draws go to penalties (modelled as 50/50).
    """
    hg, ag = model.sample_score(team1, team2, neutral=True)
    if hg > ag:
        return team1
    if ag > hg:
        return team2
    return team1 if np.random.random() < 0.5 else team2


def simulate_ko_round(pairs: List[Tuple[str, str]], model: PoissonModel) -> List[str]:
    """Simulates a full knockout round. Returns list of winners."""
    return [simulate_ko_match(t1, t2, model) for t1, t2 in pairs]


def _to_pairs(teams: List[str]) -> List[Tuple[str, str]]:
    return [(teams[i], teams[i + 1]) for i in range(0, len(teams) - 1, 2)]


def simulate_tournament(fixtures: pd.DataFrame, model: PoissonModel) -> dict:
    """
    Simulates a complete World Cup tournament.
    Returns a dict with the champion and teams remaining at each round.
    """
    standings = simulate_group_stage(fixtures, model)
    qualified = get_qualified_teams(standings)

    r32_bracket = build_r32_bracket(qualified)
    r32_winners = simulate_ko_round(r32_bracket, model)

    r16_winners = simulate_ko_round(_to_pairs(r32_winners), model)
    qf_winners = simulate_ko_round(_to_pairs(r16_winners), model)
    sf_winners = simulate_ko_round(_to_pairs(qf_winners), model)
    final_winner = simulate_ko_round(_to_pairs(sf_winners), model)

    return {
        "champion": final_winner[0] if final_winner else None,
        "finalists": sf_winners,
        "semi_finalists": qf_winners,
        "quarter_finalists": r16_winners,
        "r32": r32_winners,
        "group_standings": standings,
    }


# ------------------------------------------------------------------
# Monte Carlo
# ------------------------------------------------------------------

def run_monte_carlo(
    fixtures: pd.DataFrame,
    model: PoissonModel,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Runs n_simulations full-tournament simulations.
    Returns a DataFrame with championship/finalist/semi-finalist probabilities.
    """
    np.random.seed(seed)
    all_teams = sorted(
        set(fixtures["home_team"].tolist() + fixtures["away_team"].tolist())
    )

    champ_count: defaultdict = defaultdict(int)
    finalist_count: defaultdict = defaultdict(int)
    semi_count: defaultdict = defaultdict(int)
    qf_count: defaultdict = defaultdict(int)

    for i in range(n_simulations):
        if (i + 1) % 2000 == 0:
            print(f"  Simulation {i+1}/{n_simulations}...")

        result = simulate_tournament(fixtures, model)

        if result["champion"]:
            champ_count[result["champion"]] += 1
        for t in result["finalists"]:
            finalist_count[t] += 1
        for t in result["semi_finalists"]:
            semi_count[t] += 1
        for t in result["quarter_finalists"]:
            qf_count[t] += 1

    rows = [
        {
            "team": t,
            "champion_prob": champ_count[t] / n_simulations,
            "finalist_prob": finalist_count[t] / n_simulations,
            "semi_prob": semi_count[t] / n_simulations,
            "qf_prob": qf_count[t] / n_simulations,
        }
        for t in all_teams
    ]
    return (
        pd.DataFrame(rows)
        .sort_values("champion_prob", ascending=False)
        .reset_index(drop=True)
    )
