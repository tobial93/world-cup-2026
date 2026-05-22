"""
Poisson regression model for predicting football match scores.
Inspired by the Dixon-Coles (1997) approach: each team has attack and
defense strength parameters; goals follow independent Poisson processes.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from typing import Tuple


class PoissonModel:
    def __init__(self):
        self.attack: dict = {}
        self.defense: dict = {}
        self.home_advantage: float = 0.0
        self.base_rate: float = 0.0
        self.teams: list = []
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, df: pd.DataFrame, min_matches: int = 5) -> "PoissonModel":
        """
        Fits attack/defense strengths by maximising log-likelihood.
        df must contain: home_team, away_team, home_score, away_score.
        """
        home_counts = df["home_team"].value_counts()
        away_counts = df["away_team"].value_counts()
        all_counts = home_counts.add(away_counts, fill_value=0)
        self.teams = sorted(all_counts[all_counts >= min_matches].index.tolist())

        df_fit = df[
            df["home_team"].isin(self.teams) & df["away_team"].isin(self.teams)
        ].copy()

        n = len(self.teams)
        idx = {t: i for i, t in enumerate(self.teams)}

        home_idx = df_fit["home_team"].map(idx).values.astype(int)
        away_idx = df_fit["away_team"].map(idx).values.astype(int)
        home_goals = df_fit["home_score"].values.astype(int)
        away_goals = df_fit["away_score"].values.astype(int)

        def neg_log_likelihood(params: np.ndarray) -> float:
            attack = params[:n]
            defense = params[n : 2 * n]
            home_adv = params[2 * n]
            base = params[2 * n + 1]

            lambda_h = np.exp(base + attack[home_idx] - defense[away_idx] + home_adv)
            lambda_a = np.exp(base + attack[away_idx] - defense[home_idx])

            ll = (
                poisson.logpmf(home_goals, lambda_h).sum()
                + poisson.logpmf(away_goals, lambda_a).sum()
            )
            return -ll

        x0 = np.zeros(2 * n + 2)
        x0[-1] = np.log(1.3)  # start with ~1.3 goals per team per game

        constraints = [{"type": "eq", "fun": lambda x: x[:n].sum()}]

        print(f"Fitting Poisson model: {n} teams, {len(df_fit):,} matches...")
        result = minimize(
            neg_log_likelihood,
            x0,
            method="SLSQP",
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-9},
        )
        if not result.success:
            print(f"Warning: optimiser did not fully converge — {result.message}")

        params = result.x
        self.attack = {t: float(params[i]) for i, t in enumerate(self.teams)}
        self.defense = {t: float(params[n + i]) for i, t in enumerate(self.teams)}
        self.home_advantage = float(params[2 * n])
        self.base_rate = float(params[2 * n + 1])
        self._fitted = True

        print(f"Done. NLL={result.fun:.1f} | home_adv={self.home_advantage:.3f} | base_rate={self.base_rate:.3f}")
        return self

    # ------------------------------------------------------------------
    # Prediction helpers
    # ------------------------------------------------------------------

    def _lambdas(
        self, home_team: str, away_team: str, neutral: bool = True
    ) -> Tuple[float, float]:
        """Returns (lambda_home, lambda_away) expected goals."""
        ha = self.attack.get(home_team, 0.0)
        aa = self.attack.get(away_team, 0.0)
        hd = self.defense.get(home_team, 0.0)
        ad = self.defense.get(away_team, 0.0)
        home_adv = 0.0 if neutral else self.home_advantage

        lambda_h = np.exp(self.base_rate + ha - ad + home_adv)
        lambda_a = np.exp(self.base_rate + aa - hd)
        return float(lambda_h), float(lambda_a)

    def predict_goals(
        self, home_team: str, away_team: str, neutral: bool = True
    ) -> Tuple[float, float]:
        """Returns expected goals (home, away)."""
        return self._lambdas(home_team, away_team, neutral)

    def predict_outcome_probs(
        self,
        home_team: str,
        away_team: str,
        max_goals: int = 10,
        neutral: bool = True,
    ) -> dict:
        """
        Returns win/draw/loss probabilities and the score probability matrix.
        Keys: home_win, draw, away_win, lambda_home, lambda_away, score_matrix.
        """
        lh, la = self._lambdas(home_team, away_team, neutral)
        g = np.arange(max_goals + 1)
        hp = poisson.pmf(g, lh)
        ap = poisson.pmf(g, la)
        mat = np.outer(hp, ap)  # mat[i,j] = P(home=i, away=j)

        return {
            "home_win": float(np.tril(mat, -1).sum()),
            "draw": float(np.diag(mat).sum()),
            "away_win": float(np.triu(mat, 1).sum()),
            "lambda_home": lh,
            "lambda_away": la,
            "score_matrix": mat,
        }

    def sample_score(
        self, home_team: str, away_team: str, neutral: bool = True
    ) -> Tuple[int, int]:
        """Samples a single match result from the Poisson distributions."""
        lh, la = self._lambdas(home_team, away_team, neutral)
        return int(np.random.poisson(lh)), int(np.random.poisson(la))

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def top_attack(self, n: int = 10) -> list:
        return sorted(self.attack.items(), key=lambda x: x[1], reverse=True)[:n]

    def top_defense(self, n: int = 10) -> list:
        """Best defensive teams = lowest defense parameter."""
        return sorted(self.defense.items(), key=lambda x: x[1])[:n]

    def team_strength(self) -> pd.DataFrame:
        rows = [
            {"team": t, "attack": self.attack[t], "defense": self.defense[t]}
            for t in self.teams
        ]
        return pd.DataFrame(rows).sort_values("attack", ascending=False).reset_index(drop=True)
