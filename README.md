# Citi Bike Rebalancing Helper

Citi Bike stations run out of bikes in the morning and fill up at night. This app predicts which Manhattan stations are likely to run empty or full in the next 3 hours, so the rebalancing team knows where to go first.

**Live app:** <add your Streamlit URL here>

## What's in this repo

| File | What it is |
|---|---|
| `app.py` | The Streamlit app |
| `model.pkl` | Saved models, station list and test results (made by the notebook) |
| `Project_Code.ipynb` | Data prep, model training and comparison (run in Google Colab) |
| `requirements.txt` | Python packages the app needs |

## Data

- **Citi Bike trip history** (citibikenyc.com/system-data): 12 months of trips. We count pickups and drop-offs per station per hour.
- **Citi Bike live station feed (GBFS)**: current bikes, open docks and total docks at each station.
- **Open-Meteo**: hourly temperature and rain (historical for training, forecast for the live app).

We use 12 busy Manhattan stations with different patterns: office areas, parks and tourist spots, and residential areas. The raw trip files are too large for GitHub, so the notebook downloads them directly from Citi Bike.

## Model

We predict pickups and drop-offs per station per hour. Features are hour, day of week, month, holiday, temperature, rain, station, and trip counts from the same hour last week and the last 4 weeks.

We compared linear regression, random forest and gradient boosting against a simple baseline (same station, same hour, one week earlier). We trained on Nov 2025 to Jul 2026 and tested on Aug to Oct 2026. MAE is the average miss in trips per station per hour.

| Model | Pickups MAE | Pickups RMSE | Drop-offs MAE | Drop-offs RMSE |
|---|---|---|---|---|
| Baseline (last week) | 5.87 | 9.32 | 5.71 | 9.15 |
| Linear regression | 4.98 | 7.91 | 5.03 | 8.02 |
| Random forest | 4.81 | 7.76 | 5.13 | 8.28 |
| **Gradient boosting** | **4.75** | **7.71** | **4.96** | **8.04** |

We chose **gradient boosting** because it had the lowest MAE for both pickups and drop-offs. It is 19% better than the baseline for pickups and 13% better for drop-offs. The three models are close, which tells us most of the signal comes from simple patterns like time of day and last week's trips. RMSE is about 1.6 times MAE, so the model is usually close but has some large misses, likely at rush hour at the busiest stations.

To flag risk, the app adds up expected drop-offs minus pickups over the next 3 hours and compares that to each station's current bikes and open docks. A station is flagged when it is expected to get within 3 bikes of empty or 3 docks of full. Suggested moves aim to bring stations back to about half full.

An LLM (through Groq) can turn the results into short notes for the team. The model and rules decide which stations need help. The LLM only writes the summary.

## Run it locally

```bash
git clone <your repo URL>
cd <repo folder>
pip install -r requirements.txt
streamlit run app.py
```

To turn on the team notes, create `.streamlit/secrets.toml` with:

```toml
GROQ_API_KEY = "your-key-here"
```

Never commit this file. On Streamlit Cloud, paste the same line into the app's Secrets settings instead.

## To retrain

Open `Project_Code.ipynb` in Google Colab and run all cells. The last cell saves `model.pkl` and `requirements.txt` with matching package versions. Upload both to this repo.

## Limitations

- Demand is undercounted at stations that were often empty or full, since trip data only shows rides that happened.
- The model doesn't know about events, street closures or subway outages.
- It covers 12 stations and will go stale over time, so it should be retrained regularly.

See our business memo for the full list of limitations and risks.
