"""
Generates a DataCamp competition submission file.
Produces point predictions (expected goals) for all 104 matches.

Usage:
    python scripts/generate_submission.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from src.data.kaggle_fetcher import load_results, filter_recent_matches
from src.models.poisson_model import PoissonModel
from src.models.tournament_simulator import (
    run_monte_carlo,
    simulate_group_stage,
    get_qualified_teams,
    build_r32_bracket,
    simulate_ko_match,
    _to_pairs,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def predict_group_stage(group_fixtures: pd.DataFrame, model: PoissonModel) -> pd.DataFrame:
    rows = []
    for _, row in group_fixtures.iterrows():
        p = model.predict_outcome_probs(row["home_team"], row["away_team"], neutral=True)
        rows.append(
            {
                "match_id": row["match_id"],
                "group": row["group"],
                "home_team": row["home_team"],
                "away_team": row["away_team"],
                "match_date": row["match_date"],
                "city": row["city"],
                "pred_home_goals": round(p["lambda_home"], 2),
                "pred_away_goals": round(p["lambda_away"], 2),
                "home_win_prob": round(p["home_win"], 4),
                "draw_prob": round(p["draw"], 4),
                "away_win_prob": round(p["away_win"], 4),
            }
        )
    return pd.DataFrame(rows)


def predict_knockout_stage(
    group_fixtures: pd.DataFrame, model: PoissonModel, n_sims: int = 10_000
) -> pd.DataFrame:
    """
    Uses Monte Carlo to determine the most likely knockout bracket teams,
    then predicts outcomes for each slot.
    """
    print(f"Running {n_sims:,} simulations to determine bracket...")
    np.random.seed(42)

    # Count how often each team reaches each slot
    slot_teams: dict = {}

    for _ in range(n_sims):
        standings = simulate_group_stage(group_fixtures, model)
        qualified = get_qualified_teams(standings)
        r32 = build_r32_bracket(qualified)
        for i, (t1, t2) in enumerate(r32):
            slot_teams.setdefault(f"R32_{i+1:02d}_t1", {})
            slot_teams.setdefault(f"R32_{i+1:02d}_t2", {})
            slot_teams[f"R32_{i+1:02d}_t1"][t1] = slot_teams[f"R32_{i+1:02d}_t1"].get(t1, 0) + 1
            slot_teams[f"R32_{i+1:02d}_t2"][t2] = slot_teams[f"R32_{i+1:02d}_t2"].get(t2, 0) + 1

    # Most likely team per slot
    rows = []
    for i in range(1, 17):
        t1_counts = slot_teams.get(f"R32_{i:02d}_t1", {})
        t2_counts = slot_teams.get(f"R32_{i:02d}_t2", {})
        if not t1_counts or not t2_counts:
            continue
        t1 = max(t1_counts, key=t1_counts.get)
        t2 = max(t2_counts, key=t2_counts.get)
        p = model.predict_outcome_probs(t1, t2, neutral=True)
        rows.append(
            {
                "slot_id": f"R32_{i:02d}",
                "round": "Round of 32",
                "team1": t1,
                "team2": t2,
                "pred_team1_goals": round(p["lambda_home"], 2),
                "pred_team2_goals": round(p["lambda_away"], 2),
                "team1_win_prob": round(p["home_win"], 4),
                "draw_prob": round(p["draw"], 4),
                "team2_win_prob": round(p["away_win"], 4),
            }
        )

    return pd.DataFrame(rows)


def main():
    print("Loading data...")
    df = load_results()
    df_recent = filter_recent_matches(df, years=15)

    print("Fitting Poisson model...")
    model = PoissonModel()
    model.fit(df_recent)

    group_fixtures = pd.read_csv(DATA_DIR / "group_fixtures.csv")

    print("Predicting group stage...")
    group_preds = predict_group_stage(group_fixtures, model)
    group_preds.to_csv(OUTPUT_DIR / "group_stage_predictions.csv", index=False)
    print(f"  Saved {len(group_preds)} group predictions")

    print("Predicting knockout stage (Monte Carlo)...")
    ko_preds = predict_knockout_stage(group_fixtures, model, n_sims=5_000)
    ko_preds.to_csv(OUTPUT_DIR / "knockout_predictions.csv", index=False)
    print(f"  Saved {len(ko_preds)} knockout predictions")

    print("\nRunning championship Monte Carlo (10 000 sims)...")
    mc = run_monte_carlo(group_fixtures, model, n_simulations=10_000)
    mc.to_csv(OUTPUT_DIR / "championship_probabilities.csv", index=False)
    print(f"  Top 5 contenders:")
    print(mc[["team", "champion_prob"]].head(5).to_string(index=False))

    print("\nDone. Check data/processed/ for output files.")


if __name__ == "__main__":
    main()
