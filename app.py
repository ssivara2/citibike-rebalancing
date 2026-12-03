"""Citi Bike Rebalancing Helper.

Streamlit app that loads model.pkl (made by Project_Code.ipynb), forecasts hourly
pickups and drop-offs for 12 Manhattan stations, and flags stations likely to run
empty or full in the next few hours.

How it works:
1. Get each station's starting bikes and docks (live feed, or a slider in What if mode).
2. Predict pickups and drop-offs for each of the next 3 hours.
3. Add up drop-offs minus pickups hour by hour to see where each station is heading.
4. Flag stations that get close to empty or full, and suggest moves between them.
"""

import math
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from pandas.tseries.holiday import USFederalHolidayCalendar
from zoneinfo import ZoneInfo

st.set_page_config(page_title="Citi Bike Rebalancing Helper", page_icon="🚲", layout="wide")

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
NY = ZoneInfo("America/New_York")
HOURS_AHEAD = 3          # team needs 1-2 hours to reach a station, so look 3 hours out
SAFETY_BUFFER = 3        # flag a station when it is within 3 bikes (or docks) of empty (or full)
DEFAULT_CAPACITY = 30    # used only if the live feed can't give us a station's dock count
GBFS = "https://gbfs.citibikenyc.com/gbfs/en/"
WEATHER_SPOT = (40.7549, -73.9840)
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-20b"
TARGETS = ["pickups", "dropoffs"]
DEPOT = "Truck / depot"

STATUS_COLORS = {
    "Empty risk": [214, 39, 40],
    "Full risk": [31, 119, 180],
    "OK": [44, 160, 44],
}
STATUS_ORDER = {"Empty risk": 0, "Full risk": 1, "OK": 2}


# ---------------------------------------------------------------------------
# Load the saved model (trained in the notebook, never retrained here)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("model.pkl is missing. Run Project_Code.ipynb and add model.pkl to the repository.")
    st.stop()
except Exception as e:  # usually a scikit-learn or pandas version mismatch
    st.error(
        "Could not load model.pkl. This usually means the package versions in "
        "requirements.txt don't match the ones used in Colab.\n\n"
        f"Details: {e}"
    )
    st.stop()

models = bundle["models"]
features = bundle["features"]
stations = bundle["stations"].copy()
stations["station_id"] = stations["station_id"].astype(str)
profile = bundle["profile"].copy()
profile["station_id"] = profile["station_id"].astype(str)
STATION_IDS = list(stations["station_id"])

# Streamlit reruns this whole file on every click, so anything we want to keep between
# clicks (the log and the latest LLM notes) lives in session_state.
if "log" not in st.session_state:
    st.session_state["log"] = []
if "summary" not in st.session_state:
    st.session_state["summary"] = None


# ---------------------------------------------------------------------------
# Outside data: live station feed and weather forecast
# ---------------------------------------------------------------------------
# cache_data saves the result so we don't call Citi Bike on every click.
# ttl=120 means the saved copy is refreshed after 2 minutes.
@st.cache_data(ttl=120, show_spinner=False)
def get_live_stations():
    """Current bikes and open docks for our stations, from the Citi Bike GBFS feed."""
    info = requests.get(GBFS + "station_information.json", timeout=15)
    status = requests.get(GBFS + "station_status.json", timeout=15)
    info.raise_for_status()
    status.raise_for_status()

    info = pd.DataFrame(info.json()["data"]["stations"])
    status = pd.DataFrame(status.json()["data"]["stations"])
    for col in ["short_name", "name", "capacity"]:
        if col not in info:
            info[col] = None
    live = info[["station_id", "short_name", "name", "capacity"]].merge(
        status[["station_id", "num_bikes_available", "num_docks_available"]], on="station_id"
    )

    # Trip data uses the station's short number (like 6432.09), which the feed calls short_name.
    rows = []
    for _, s in stations.iterrows():
        match = live[live["short_name"].astype(str) == s["station_id"]]
        if match.empty:
            match = live[live["name"] == s["name"]]
        if match.empty:
            continue
        m = match.iloc[0]
        rows.append({
            "station_id": s["station_id"],
            "capacity": int(m["capacity"]) if pd.notna(m["capacity"]) else None,
            "bikes": int(m["num_bikes_available"]),
            "docks": int(m["num_docks_available"]),
        })
    return pd.DataFrame(rows), datetime.now(NY).strftime("%I:%M %p").lstrip("0")


@st.cache_data(ttl=1800, show_spinner=False)
def get_weather_forecast():
    """Hourly temperature (F) and rain (inches) for Midtown from Open-Meteo."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": WEATHER_SPOT[0],
            "longitude": WEATHER_SPOT[1],
            "hourly": "temperature_2m,precipitation",
            "temperature_unit": "fahrenheit",
            "precipitation_unit": "inch",
            "timezone": "America/New_York",
            "forecast_days": 2,
        },
        timeout=15,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({
        "time": pd.to_datetime(h["time"]),
        "temperature": h["temperature_2m"],
        "precipitation": h["precipitation"],
    })


# ---------------------------------------------------------------------------
# Forecast, risk and actions
# ---------------------------------------------------------------------------
def forecast(hours, weather):
    """Predict pickups and drop-offs for every station and hour.

    hours: list of local timestamps. weather: dict of time -> (temperature, precipitation).
    """
    holidays = USFederalHolidayCalendar().holidays(start=min(hours), end=max(hours))
    rows = []
    for t in hours:
        temp, rain = weather[t]
        for sid in STATION_IDS:
            rows.append({
                "station_id": sid, "time": t, "hour": t.hour, "day_of_week": t.dayofweek,
                "month": t.month, "is_holiday": int(t.normalize() in holidays),
                "temperature": temp, "precipitation": rain,
            })
    # The model also needs "same hour last week" and "4-week average" trip counts. The app has
    # no live trip history, so it looks up the typical values saved in the notebook (profile).
    X = pd.DataFrame(rows).merge(profile, on=["station_id", "day_of_week", "hour"], how="left")

    for target in TARGETS:
        # Rebuild the columns exactly as the model saw them in training, in the same order.
        # Station columns are 0/1 flags like station_6432.09.
        for col in features[target]:
            if col.startswith("station_"):
                X[col] = (X["station_id"] == col[len("station_"):]).astype(int)
            elif col not in X:
                X[col] = 0
        X[features[target]] = X[features[target]].fillna(0)
        X[target] = models[target].predict(X[features[target]]).clip(0)
    return X[["station_id", "time", "temperature", "precipitation"] + TARGETS]


def when_text(step):
    return "now" if step == 0 else f"in about {step} hour{'s' if step > 1 else ''}"


def assess(fc, start):
    """Combine the forecast with each station's starting bikes and docks."""
    out = []
    for sid, g in fc.sort_values("time").groupby("station_id"):
        bikes0 = start.loc[sid, "bikes"]
        docks0 = start.loc[sid, "docks"]
        # Running total of drop-offs minus pickups. Positive = station gaining bikes.
        net = (g["dropoffs"] - g["pickups"]).cumsum().to_numpy()
        bikes_path = np.concatenate([[bikes0], bikes0 + net])   # index 0 = now
        docks_path = np.concatenate([[docks0], docks0 - net])

        # Trip data undercounts demand at stations that were often empty or full, so we flag
        # a station a few bikes early (SAFETY_BUFFER) instead of waiting until it hits 0.
        # If a station is at risk of both, the one that happens first wins.
        empty_steps = np.where(bikes_path <= SAFETY_BUFFER)[0]
        full_steps = np.where(docks_path <= SAFETY_BUFFER)[0]
        status, step = "OK", None
        if len(empty_steps) and (not len(full_steps) or empty_steps[0] <= full_steps[0]):
            status, step = "Empty risk", int(empty_steps[0])
        elif len(full_steps):
            status, step = "Full risk", int(full_steps[0])

        # Moves aim to bring a station back to about half full, which leaves room both ways.
        # Broken bikes and docks aren't counted, so "usable" can be less than the dock count.
        usable = bikes0 + docks0
        target_level = usable / 2
        # Can't add more bikes than there are open docks, or take more than are there now.
        need = min(int(docks0), max(0, math.ceil(target_level - bikes_path.min()))) if status == "Empty risk" else 0
        extra = min(int(bikes0), max(0, math.ceil(bikes_path.max() - target_level))) if status == "Full risk" else 0

        out.append({
            "station_id": sid, "bikes": int(bikes0), "docks": int(docks0), "usable": int(usable),
            "pickups_next": float(g["pickups"].sum()), "dropoffs_next": float(g["dropoffs"].sum()),
            "lowest_bikes": float(bikes_path.min()), "status": status,
            "when": when_text(step) if step is not None else "",
            "step": step if step is not None else 99, "need": need, "extra": extra,
            "path": bikes_path,
        })
    risk = pd.DataFrame(out).merge(stations, on="station_id")
    risk["order"] = risk["status"].map(STATUS_ORDER)
    return risk.sort_values(["order", "step"]).reset_index(drop=True)


def km_between(a, b):
    return math.sqrt(((a["lat"] - b["lat"]) * 111) ** 2 + ((a["lon"] - b["lon"]) * 84) ** 2)


def suggest_moves(risk):
    """Pair stations that will run low with nearby stations that will have extra bikes.

    Simple greedy approach: start with the most urgent station that needs bikes, take
    bikes from the closest station with extra, and repeat. Any shortfall comes from a
    truck or depot, and any leftover extra goes back to one. This does not plan truck
    routes, which is a much harder problem.
    """
    needs = risk[risk["need"] > 0].sort_values("step")
    givers = {r["station_id"]: dict(r) for _, r in risk[risk["extra"] > 0].iterrows()}
    left = {sid: r["extra"] for sid, r in givers.items()}
    moves = []
    for _, n in needs.iterrows():
        still_needed = n["need"]
        for sid in sorted(left, key=lambda s: km_between(n, givers[s])):
            if still_needed <= 0:
                break
            if left[sid] <= 0:
                continue
            k = min(still_needed, left[sid])
            moves.append({"from": f"{givers[sid]['name']} ({givers[sid]['area']})",
                          "to": f"{n['name']} ({n['area']})", "bikes": int(k), "urgency": n["when"]})
            left[sid] -= k
            still_needed -= k
        if still_needed > 0:
            moves.append({"from": DEPOT, "to": f"{n['name']} ({n['area']})",
                          "bikes": int(still_needed), "urgency": n["when"]})
    for sid, k in left.items():
        if k > 0:
            g = givers[sid]
            moves.append({"from": f"{g['name']} ({g['area']})", "to": DEPOT,
                          "bikes": int(k), "urgency": g["when"]})
    return pd.DataFrame(moves, columns=["from", "to", "bikes", "urgency"])


def groq_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


def write_summary(risk, moves, weather_note):
    lines = []
    for _, r in risk[risk["status"] != "OK"].iterrows():
        lines.append(
            f"{r['name']} ({r['area']}, {r['area_type']}): {r['status']} {r['when']}, "
            f"{r['bikes']} bikes and {r['docks']} open docks now, about {r['pickups_next']:.0f} pickups "
            f"and {r['dropoffs_next']:.0f} drop-offs expected in the next {HOURS_AHEAD} hours."
        )
    for _, m in moves.iterrows():
        lines.append(f"Suggested move: {m['bikes']} bikes from {m['from']} to {m['to']}.")
    lines.append(f"Weather: {weather_note}.")
    facts = "\n".join(lines)

    r = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {groq_key()}"},
        json={
            "model": GROQ_MODEL,
            "temperature": 0,
            "messages": [{
                "role": "user",
                "content": "You write short notes for a Citi Bike rebalancing team. Using only the facts below, "
                           "write 3 to 5 short bullet points in plain language: which stations to visit first and why, "
                           "and any weather to watch. Do not add stations, moves or numbers that are not in the facts.\n\n"
                           + facts,
            }],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Sidebar: choose live or "what if"
# ---------------------------------------------------------------------------
st.title("🚲 Citi Bike Rebalancing Helper")
st.caption(
    f"Flags Manhattan stations likely to run out of bikes or docks in the next {HOURS_AHEAD} hours, "
    "so the rebalancing team knows where to go first."
)

with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Live (right now)", "What if"],
                    help="Live uses the current Citi Bike feed and weather forecast. "
                         "What if lets you pick any day, time and weather.")

live, live_time, live_error = None, None, None
try:
    live, live_time = get_live_stations()
except Exception as e:
    live_error = str(e)

if mode == "Live (right now)" and (live is None or live.empty):
    st.warning("The live Citi Bike feed isn't available right now, so the app switched to What if mode.")
    mode = "What if"

if mode == "Live (right now)":
    now = pd.Timestamp(datetime.now(NY).replace(tzinfo=None)).floor("h")
    hours = [now + pd.Timedelta(hours=i) for i in range(HOURS_AHEAD)]
    weather = {t: (60.0, 0.0) for t in hours}
    weather_note = "forecast not available, assumed 60°F and dry"
    try:
        wf = get_weather_forecast().set_index("time")
        weather = {t: (float(wf.loc[t, "temperature"]), float(wf.loc[t, "precipitation"])) for t in hours}
        temps = [w[0] for w in weather.values()]
        rain = sum(w[1] for w in weather.values())
        weather_note = f"{min(temps):.0f}–{max(temps):.0f}°F, {rain:.2f} in of rain expected"
    except Exception:
        st.info("Weather forecast isn't available, so the app assumed 60°F and no rain.")

    start = stations[["station_id"]].merge(live, on="station_id", how="left")
    missing = start["bikes"].isna()
    if missing.any():
        st.info(f"{missing.sum()} station(s) weren't in the live feed. They are shown as half full.")
    start["capacity"] = start["capacity"].fillna(DEFAULT_CAPACITY)
    start["bikes"] = start["bikes"].fillna((start["capacity"] / 2).round())
    start["docks"] = start["docks"].fillna(start["capacity"] - start["bikes"])
    start = start.set_index("station_id")
    st.sidebar.caption(f"Station counts as of {live_time}. Refreshes every 2 minutes.")
else:
    with st.sidebar:
        day = st.date_input("Day", value=datetime.now(NY).date())
        hour = st.slider("Start hour", 0, 23, 8, format="%d:00")
        temp = st.slider("Temperature (°F)", 0, 100, 60)
        rain = st.slider("Rain per hour (inches)", 0.0, 0.5, 0.0, step=0.05)
        fullness = st.slider("How full stations are at the start (%)", 0, 100, 50, step=5,
                             help="What if mode doesn't know real station levels, so pick a starting point.")
    first = pd.Timestamp(day) + pd.Timedelta(hours=hour)
    hours = [first + pd.Timedelta(hours=i) for i in range(HOURS_AHEAD)]
    weather = {t: (float(temp), float(rain)) for t in hours}
    weather_note = f"{temp}°F, {rain:.2f} in of rain per hour"

    start = stations[["station_id"]].copy()
    caps = live.set_index("station_id")["capacity"] if live is not None and not live.empty else pd.Series(dtype=float)
    start["capacity"] = start["station_id"].map(caps).fillna(DEFAULT_CAPACITY)
    start["bikes"] = (start["capacity"] * fullness / 100).round()
    start["docks"] = start["capacity"] - start["bikes"]
    start = start.set_index("station_id")
    if live is None or live.empty:
        st.sidebar.caption(f"Dock counts unavailable, so each station is assumed to have {DEFAULT_CAPACITY} docks.")

fc = forecast(hours, weather)
risk = assess(fc, start)
moves = suggest_moves(risk)

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
plan_tab, log_tab, model_tab, about_tab = st.tabs(["Plan", "Log", "Model performance", "About"])

with plan_tab:
    window = f"{hours[0]:%a %b %d, %I %p} to {(hours[-1] + pd.Timedelta(hours=1)):%I %p}".replace(" 0", " ")
    st.subheader(f"Station risk: {window}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Empty risk", int((risk["status"] == "Empty risk").sum()))
    c2.metric("Full risk", int((risk["status"] == "Full risk").sum()))
    c3.metric("OK", int((risk["status"] == "OK").sum()))

    map_data = risk.copy()
    map_data["color"] = map_data["status"].map(STATUS_COLORS)
    map_data["when"] = map_data["when"].replace("", "-")
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_data[["name", "area", "status", "when", "bikes", "docks", "lat", "lon", "color"]].to_dict("records"),
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius=140,
        radius_min_pixels=7,
        pickable=True,
    )
    st.pydeck_chart(pdk.Deck(
        map_style=None,
        initial_view_state=pdk.ViewState(latitude=40.76, longitude=-73.975, zoom=11.2),
        layers=[layer],
        tooltip={"html": "<b>{name}</b><br/>{area}<br/>{status} ({when})<br/>{bikes} bikes, {docks} open docks"},
    ))
    st.caption("🔴 Empty risk  🔵 Full risk  🟢 OK. Hover over a station for details.")

    # Station details
    st.subheader("Station details")
    labels = {f"{r['name']} ({r['area']}): {r['status']}": i for i, r in risk.iterrows()}
    pick = st.selectbox("Pick a station (riskiest first)", list(labels))
    r = risk.loc[labels[pick]]
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Bikes at start", r["bikes"])
    d2.metric("Open docks at start", r["docks"])
    d3.metric("Status", r["status"])
    d4.metric("When", r["when"] or "-")

    steps = ["Start"] + [f"{t + pd.Timedelta(hours=1):%I %p}".lstrip("0") for t in hours]
    chart = pd.DataFrame({
        "Expected bikes": np.round(r["path"], 1),
        "Empty line": [SAFETY_BUFFER] * len(steps),
        "Full line": [r["usable"] - SAFETY_BUFFER] * len(steps),
    }, index=pd.Index(steps, name="Time"))
    st.line_chart(chart, color=["#2ca02c", "#d62728", "#1f77b4"])
    detail = fc[fc["station_id"] == r["station_id"]].copy()
    detail["Hour"] = detail["time"].dt.strftime("%I %p").str.lstrip("0")
    st.dataframe(
        detail[["Hour", "pickups", "dropoffs", "temperature", "precipitation"]]
        .rename(columns={"pickups": "Expected pickups", "dropoffs": "Expected drop-offs",
                         "temperature": "Temp (°F)", "precipitation": "Rain (in)"}).round(1),
        hide_index=True,
    )

    # Action list
    st.subheader("Suggested moves")
    if moves.empty:
        st.success("No moves needed in this window.")
    else:
        st.caption("Tick the moves the team acted on, then save them to the log.")
        table = moves.rename(columns={"from": "From", "to": "To", "bikes": "Bikes", "urgency": "Needed"})
        table.insert(0, "Acted on", False)
        edited = st.data_editor(table, hide_index=True, disabled=["From", "To", "Bikes", "Needed"], key="moves_editor")
        if st.button("Save to log"):
            stamp = datetime.now(NY).strftime("%Y-%m-%d %I:%M %p")
            for _, m in edited.iterrows():
                to_name = m["To"]
                match = risk[(risk["name"] + " (" + risk["area"] + ")") == to_name]
                if match.empty:
                    match = risk[(risk["name"] + " (" + risk["area"] + ")") == m["From"]]
                st.session_state["log"].append({
                    "Logged at": stamp, "Mode": mode, "Move": f"{m['Bikes']} bikes: {m['From']} → {m['To']}",
                    "Acted on": bool(m["Acted on"]),
                    "station_id": match.iloc[0]["station_id"] if not match.empty else None,
                    "Bikes then": int(match.iloc[0]["bikes"]) if not match.empty else None,
                    "Status then": match.iloc[0]["status"] if not match.empty else None,
                })
            st.success("Saved. See the Log tab.")

    # Plain-language notes
    st.subheader("Notes for the team")
    if not groq_key():
        st.caption("Add GROQ_API_KEY in the app's Secrets to turn this on.")
    elif risk["status"].eq("OK").all():
        st.caption("Nothing to summarize. All stations look OK.")
    elif st.button("Write notes for the team"):
        with st.spinner("Writing notes..."):
            try:
                st.session_state["summary"] = write_summary(risk, moves, weather_note)
            except Exception as e:
                st.session_state["summary"] = None
                st.error(f"Couldn't reach Groq right now. The table above still has everything. ({e})")
    if st.session_state["summary"]:
        st.markdown(st.session_state["summary"])
        st.caption("Written by an LLM from the numbers above. The model and rules decide which stations need help.")

with log_tab:
    st.subheader("Recommendation log")
    if not st.session_state["log"]:
        st.caption("Nothing logged yet. Save moves from the Plan tab.")
    else:
        log = pd.DataFrame(st.session_state["log"])
        if live is not None and not live.empty:
            log["Bikes now"] = log["station_id"].map(live.set_index("station_id")["bikes"])
        show = log.drop(columns=["station_id"])
        st.dataframe(show, hide_index=True)
        st.download_button("Download log (CSV)", show.to_csv(index=False), "recommendation_log.csv", "text/csv")
        st.caption(
            "\"Bikes now\" comes from the live feed, so you can see what happened after a move. "
            "This log resets when the app restarts, so download it to keep it."
        )

with model_tab:
    st.subheader("How accurate is the model?")
    st.write(
        f"We trained on earlier months and tested on **{bundle['test_period']}**, which the model never saw. "
        "Numbers are the average miss in bikes per station per hour (MAE) and a version that weighs big misses more (RMSE). "
        "Lower is better."
    )
    results = bundle["results"].copy()
    for target in TARGETS:
        part = results[results["target"] == target].drop(columns="target").set_index("model")
        base = part.loc["Baseline (last week)", "MAE"]
        best_name = bundle["best"][target]
        gain = (base - part.loc[best_name, "MAE"]) / base * 100 if base else 0
        st.markdown(f"**{target.capitalize()}**: best model is **{best_name}**, "
                    f"{gain:.0f}% lower MAE than the same-hour-last-week baseline.")
        st.dataframe(part)
        st.bar_chart(part["MAE"])

with about_tab:
    st.subheader("About this app")
    st.markdown(f"""
**What it does.** Forecasts hourly pickups and drop-offs at 12 busy Manhattan Citi Bike stations
(office, park/tourist and residential areas), then compares the forecast with each station's bikes and docks
to flag stations likely to run empty or full in the next {HOURS_AHEAD} hours.

**How to use it.**
1. Pick **Live** to see right now, or **What if** to try any day, time and weather.
2. Check the map. Red stations need bikes, blue stations need bikes taken away.
3. Pick a station to see its forecast, then use the suggested moves.
4. Tick the moves the team acted on and save them to the log.

**Data.**
- Citi Bike trip history (citibikenyc.com/system-data), 12 months through {bundle['data_through']}
- Citi Bike live station feed (GBFS) for current bikes and docks
- Open-Meteo hourly weather

**Rules we use.** A station is flagged when it is expected to get within {SAFETY_BUFFER} bikes of empty
or {SAFETY_BUFFER} docks of full. Suggested moves try to bring stations back to about half full.

**When not to trust it.**
- Special events, parades, marathons, street closures or subway outages
- Severe weather the model hasn't seen much of
- Stations that were empty or full a lot in the past. Trip data only shows rides that happened,
  so demand at those stations is undercounted. Treat the forecast as a minimum.
- Stations other than these 12, or months far after {bundle['data_through']}. The model should be retrained.
- What if mode assumes how full stations are at the start, so it shows patterns, not real levels.
""")
