# World Cup 2026 Prediction Model

A machine learning project to predict match outcomes, scores, corners and cards
for all 104 matches of the 2026 FIFA World Cup.

Built as part of the [DataCamp World Cup 2026 Competition](https://app.datacamp.com/learn/competitions/world-cup-prediction).

## Project Structure

```
world-cup-2026/
├── data/
│   ├── raw/              # Downloaded datasets (not tracked by git)
│   └── processed/        # Cleaned, feature-engineered data
├── notebooks/
│   ├── 01_eda.ipynb      # Exploratory data analysis
│   ├── 02_features.ipynb # Feature engineering
│   └── 03_modeling.ipynb # Model training & evaluation
├── src/
│   ├── data/
│   │   ├── kaggle_fetcher.py       # Historical results from Kaggle
│   │   └── api_football_fetcher.py # Current team stats via API
│   ├── models/           # Poisson regression, XGBoost, simulation
│   └── utils/            # Shared helpers
├── dashboard/            # Streamlit dashboard
├── requirements.txt
└── setup.bat             # Windows setup script
```

## Tech Stack

- **Python** — data processing and modeling
- **Pandas / NumPy** — data manipulation
- **Scikit-learn / XGBoost** — machine learning
- **Scipy** — Poisson distribution modeling
- **Streamlit** — interactive dashboard
- **Plotly** — visualizations

## Data Sources

| Source | Usage |
|---|---|
| Kaggle: International Football Results | 45k+ historical match results |
| API-Football | Current team stats, recent form |
| Transfermarkt | Squad market values (proxy for team quality) |
| FBref | xG and advanced match statistics |
| FIFA Rankings | Official team strength rankings |

## Modeling Approach

1. **Baseline** — FIFA ranking difference as win probability
2. **Poisson Regression** — model home/away goals as independent Poisson processes
3. **XGBoost** — combine Elo rating, recent form, squad value, head-to-head record
4. **Monte Carlo Simulation** — simulate the full tournament 10,000x to fill knockout bracket

## Setup

```bash
# Clone the repo
git clone https://github.com/tobial93/world-cup-2026.git
cd world-cup-2026

# Run setup (creates venv and installs dependencies)
setup.bat

# Copy and fill in your API keys
copy .env.example .env
```

## Author

Tobi Lewen — Data Engineer & BI Consultant
[LinkedIn](https://linkedin.com/in/tobial93) | [GitHub](https://github.com/tobial93)
