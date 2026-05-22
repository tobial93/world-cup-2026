"""
Streamlit dashboard for FIFA World Cup 2026 predictions.
Run: streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data.kaggle_fetcher import load_results, filter_recent_matches
from src.features.feature_builder import compute_elo_ratings, get_team_elo
from src.models.poisson_model import PoissonModel
from src.models.tournament_simulator import run_monte_carlo, simulate_group_stage

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="World Cup 2026 Predictions",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚽ WC 2026")
    st.markdown("---")
    n_sims = st.select_slider(
        "Monte Carlo simulations",
        options=[1_000, 2_000, 5_000, 10_000, 20_000],
        value=5_000,
    )
    neutral_venue = st.checkbox("Neutral venue (no home advantage)", value=True)
    years_history = st.slider("Years of historical data", 5, 20, 12)
    st.markdown("---")
    st.caption("More simulations = more stable probabilities, but slower.")


# ── Data loading (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading historical data & fitting model…")
def load_model(years: int):
    df = load_results()
    df_recent = filter_recent_matches(df, years=years)
    model = PoissonModel()
    model.fit(df_recent, min_matches=5)
    elo_df = compute_elo_ratings(df_recent)
    return df_recent, model, elo_df


@st.cache_data(show_spinner=False)
def load_fixtures():
    gf = pd.read_csv(DATA_DIR / "group_fixtures.csv")
    ko = pd.read_csv(DATA_DIR / "knockout_slots.csv")
    return gf, ko


# ── Load ──────────────────────────────────────────────────────────────────────
try:
    df_recent, model, elo_df = load_model(years_history)
    group_fixtures, knockout_slots = load_fixtures()
    data_ok = True
except FileNotFoundError as e:
    data_ok = False
    st.error(f"Data not found: {e}\n\nRun `python src/data/kaggle_fetcher.py` first.")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Match Predictor", "🏆 Tournament Simulator", "📈 Team Strengths", "🗓️ Fixtures"]
)

if data_ok:
    # ── Tab 1: Match Predictor ────────────────────────────────────────────────
    with tab1:
        st.header("Head-to-Head Match Predictor")
        all_teams = sorted(
            set(group_fixtures["home_team"].tolist() + group_fixtures["away_team"].tolist())
        )

        col1, col2 = st.columns(2)
        with col1:
            home_team = st.selectbox("Home Team", all_teams, index=all_teams.index("Argentina"))
        with col2:
            away_team = st.selectbox(
                "Away Team",
                [t for t in all_teams if t != home_team],
                index=[t for t in all_teams if t != home_team].index("Brazil")
                if "Brazil" in all_teams and home_team != "Brazil"
                else 0,
            )

        if st.button("Predict", type="primary"):
            probs = model.predict_outcome_probs(home_team, away_team, neutral=neutral_venue)
            lh, la = probs["lambda_home"], probs["lambda_away"]

            c1, c2, c3 = st.columns(3)
            c1.metric(f"{home_team} Win", f"{probs['home_win']:.1%}")
            c2.metric("Draw", f"{probs['draw']:.1%}")
            c3.metric(f"{away_team} Win", f"{probs['away_win']:.1%}")

            st.markdown("---")
            st.subheader("Score Probability Heatmap")

            mat = probs["score_matrix"][:8, :8]
            fig = px.imshow(
                mat * 100,
                labels={"x": f"{away_team} goals", "y": f"{home_team} goals", "color": "Prob %"},
                x=[str(i) for i in range(8)],
                y=[str(i) for i in range(8)],
                color_continuous_scale="Blues",
                text_auto=".1f",
            )
            fig.update_layout(title=f"Score probabilities (%) — {home_team} vs {away_team}")
            st.plotly_chart(fig, use_container_width=True)

            # Most likely scores
            flat_idx = np.argsort(mat.ravel())[::-1][:5]
            rows_idx, cols_idx = np.unravel_index(flat_idx, mat.shape)
            likely = pd.DataFrame(
                {
                    "Score": [f"{r}-{c}" for r, c in zip(rows_idx, cols_idx)],
                    "Probability": [f"{mat[r, c]:.2%}" for r, c in zip(rows_idx, cols_idx)],
                }
            )
            st.subheader("5 Most Likely Scorelines")
            st.dataframe(likely, use_container_width=True, hide_index=True)

    # ── Tab 2: Tournament Simulator ───────────────────────────────────────────
    with tab2:
        st.header("Full Tournament Monte Carlo Simulation")
        st.markdown(
            f"Simulate the entire World Cup **{n_sims:,} times** to estimate "
            "each team's probability of winning the tournament."
        )

        if st.button(f"Run {n_sims:,} simulations", type="primary"):
            with st.spinner(f"Simulating {n_sims:,} tournaments…"):
                results = run_monte_carlo(
                    group_fixtures, model, n_simulations=n_sims, seed=42
                )
            st.session_state["mc_results"] = results
            st.success("Simulation complete!")

        if "mc_results" in st.session_state:
            results: pd.DataFrame = st.session_state["mc_results"]

            st.subheader("Championship Probability")
            top_n = st.slider("Show top N teams", 5, 48, 16)
            top = results.head(top_n).copy()

            fig = px.bar(
                top,
                x="team",
                y="champion_prob",
                color="champion_prob",
                color_continuous_scale="Reds",
                labels={"team": "", "champion_prob": "Win probability"},
                text=top["champion_prob"].map(lambda v: f"{v:.1%}"),
            )
            fig.update_layout(showlegend=False, yaxis_tickformat=".0%", height=400)
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Reach probabilities")
            cols_to_show = ["team", "champion_prob", "finalist_prob", "semi_prob", "qf_prob"]
            display = results[cols_to_show].copy()
            for c in cols_to_show[1:]:
                display[c] = display[c].map("{:.1%}".format)
            st.dataframe(display, use_container_width=True, hide_index=True)

        else:
            st.info("Press the button above to run the simulation.")

    # ── Tab 3: Team Strengths ─────────────────────────────────────────────────
    with tab3:
        st.header("Team Strength Parameters (Poisson Model)")

        strength_df = model.team_strength()
        ref_date = pd.Timestamp("2026-06-11")
        elo_now = {
            t: get_team_elo(elo_df, t, ref_date) for t in strength_df["team"]
        }
        strength_df["elo"] = strength_df["team"].map(elo_now)

        fig = px.scatter(
            strength_df,
            x="defense",
            y="attack",
            text="team",
            color="elo",
            color_continuous_scale="RdYlGn",
            labels={
                "attack": "Attack strength (higher = better)",
                "defense": "Defense strength (lower = harder to score against)",
                "elo": "Elo rating",
            },
            hover_data={"team": True, "attack": ":.3f", "defense": ":.3f", "elo": ":.0f"},
        )
        fig.update_traces(textposition="top center", marker_size=8)
        fig.update_layout(height=600, title="Team attack vs defence (Poisson parameters)")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Full strength table")
        display = strength_df.copy()
        display["attack"] = display["attack"].map("{:.3f}".format)
        display["defense"] = display["defense"].map("{:.3f}".format)
        display["elo"] = display["elo"].map("{:.0f}".format)
        st.dataframe(display, use_container_width=True, hide_index=True)

    # ── Tab 4: Fixtures ───────────────────────────────────────────────────────
    with tab4:
        st.header("Group Stage Fixtures")

        group_filter = st.multiselect(
            "Filter by group",
            sorted(group_fixtures["group"].unique()),
            default=sorted(group_fixtures["group"].unique()),
        )
        filtered = group_fixtures[group_fixtures["group"].isin(group_filter)]

        # Add Poisson predictions
        preds = []
        for _, row in filtered.iterrows():
            p = model.predict_outcome_probs(row["home_team"], row["away_team"], neutral=True)
            preds.append(
                {
                    "match_id": row["match_id"],
                    "group": row["group"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "match_date": row["match_date"],
                    "city": row["city"],
                    "home_win%": f"{p['home_win']:.0%}",
                    "draw%": f"{p['draw']:.0%}",
                    "away_win%": f"{p['away_win']:.0%}",
                    "exp_home_goals": f"{p['lambda_home']:.1f}",
                    "exp_away_goals": f"{p['lambda_away']:.1f}",
                }
            )

        st.dataframe(pd.DataFrame(preds), use_container_width=True, hide_index=True)

        st.subheader("Knockout Bracket Slots")
        st.dataframe(knockout_slots, use_container_width=True, hide_index=True)
