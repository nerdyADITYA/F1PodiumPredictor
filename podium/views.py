from django.shortcuts import render
from .models import Driver
import pandas as pd
import os
from django.conf import settings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import numpy as np

# ======================================================
# LOAD DATA & TRAIN MODELS ONCE (PRODUCTION SAFE)
# ======================================================

CSV_PATH = os.path.join(settings.BASE_DIR, "podium", "F1_2024.csv")

df = pd.read_csv(CSV_PATH)
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

# Convert Rainfall to numeric
df["Rainfall"] = (df["Rainfall"] == "TRUE").astype(int)

FEATURES = [
    "QualiPosition", "AvgLapTime", "FastestLap",
    "PitStops", "TyreStints", "WeatherTemp",
    "Rainfall", "DidNotFinish"
]

X_cls = df[FEATURES]
y_cls = df["Podium"]

X_reg = df[FEATURES]
y_reg = df["FinalPosition"]

X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_cls = scaler.fit_transform(X_train_cls)
X_test_cls = scaler.transform(X_test_cls)
X_train_reg = scaler.transform(X_train_reg)
X_test_reg = scaler.transform(X_test_reg)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_cls, y_train_cls)

reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(X_train_reg, y_train_reg)

MODEL_ACCURACY = clf.score(X_test_cls, y_test_cls) * 100

RACE_NAMES = sorted(df["Event"].unique().tolist())

# ======================================================
# VIEWS
# ======================================================

def index(request):
    context = {}
    context["model_accuracy"] = MODEL_ACCURACY
    context["race_names"] = RACE_NAMES

    selected_race = (
        request.POST.get("race_name")
        or request.GET.get("race_name")
        or (RACE_NAMES[0] if RACE_NAMES else None)
    )

    race_df = df[df["Event"] == selected_race].copy() if selected_race else df.copy()
    race_df.reset_index(drop=True, inplace=True)

    context["selected_race"] = selected_race
    user_prediction_data = None

    if request.method == "POST" and request.POST.get("driver_name"):
        driver_name = request.POST.get("driver_name")
        quali = int(request.POST.get("quali"))
        avg_lap = parse_user_lap_time(request.POST.get("avg_lap"))
        fastest_lap = parse_user_lap_time(request.POST.get("fastest_lap"))
        pit_stops = int(request.POST.get("pit_stops"))
        tyre_stints = int(request.POST.get("tyre_stints"))
        temp = float(request.POST.get("temp"))
        rain = float(request.POST.get("rain"))
        dnf = int(request.POST.get("dnf", 0))
        race_name = request.POST.get("race_name")

        race_df = df[df["Event"] == race_name].copy()
        race_df.reset_index(drop=True, inplace=True)
        context["selected_race"] = race_name

        user_features = [[
            quali, avg_lap, fastest_lap,
            pit_stops, tyre_stints, temp, rain, dnf
        ]]

        user_scaled_cls = scaler.transform(user_features)
        user_scaled_reg = scaler.transform(user_features)

        pred_podium = clf.predict(user_scaled_cls)[0]
        pred_position_raw = reg.predict(user_scaled_reg)[0]

        pred_prob = clf.predict_proba(user_scaled_cls)[0]
        podium_probability = pred_prob[1] * 100 if len(pred_prob) > 1 else 0

        user_prediction_data = {
            "driver_name": driver_name,
            "raw_prediction": pred_position_raw,
            "pred_podium": pred_podium,
            "podium_probability": podium_probability,
            "user_features": user_features[0],
        }

    all_features = race_df[FEATURES].copy()

    if user_prediction_data:
        mask = race_df["Driver"] == user_prediction_data["driver_name"]
        if mask.any():
            idx = race_df[mask].index[0]
            all_features.iloc[idx] = user_prediction_data["user_features"]

    all_scaled = scaler.transform(all_features)

    all_podium_preds = clf.predict(all_scaled)
    all_position_preds = reg.predict(all_scaled)
    all_podium_probs = clf.predict_proba(all_scaled)

    race_predictions = []

    for idx, row in race_df.iterrows():
        is_user = user_prediction_data and row["Driver"] == user_prediction_data["driver_name"]

        display_quali = (
            user_prediction_data["user_features"][0]
            if is_user else int(row["QualiPosition"])
        )

        display_avg = (
            format_lap_time(user_prediction_data["user_features"][1])
            if is_user else format_lap_time(row["AvgLapTime"])
        )

        display_fastest = (
            format_lap_time(user_prediction_data["user_features"][2])
            if is_user else format_lap_time(row["FastestLap"])
        )

        original_prob = all_podium_probs[idx][1] * 100 if len(all_podium_probs[idx]) > 1 else 0

        race_predictions.append({
            "driver_name": row["Driver"],
            "quali": display_quali,
            "avg_lap": display_avg,
            "fastest_lap": display_fastest,
            "raw_prediction": all_position_preds[idx],
            "podium_probability": f"{original_prob:.1f}%",
            "original_podium_prob": original_prob,
            "is_user_modified": is_user,
        })

    race_predictions.sort(key=lambda x: x["raw_prediction"])

    for i, pred in enumerate(race_predictions):
        position = i + 1
        is_podium = position <= 3
        original_prob = pred["original_podium_prob"]

        if is_podium and original_prob < 50:
            pred["podium_probability"] = f"{max(original_prob, 75):.1f}%"
        elif not is_podium and original_prob > 50:
            pred["podium_probability"] = f"{min(original_prob, 25):.1f}%"

        pred["predicted_position"] = position
        pred["podium"] = "Yes" if is_podium else "No"

        del pred["raw_prediction"]
        del pred["original_podium_prob"]

    context["race_predictions"] = race_predictions

    if user_prediction_data:
        user_entry = next(
            (p for p in race_predictions if p["driver_name"] == user_prediction_data["driver_name"]),
            None
        )

        if user_entry:
            pos = user_entry["predicted_position"]
            is_podium = pos <= 3

            context.update({
                "driver_name": user_prediction_data["driver_name"],
                "pred_podium": "Yes" if is_podium else "No",
                "pred_position": pos,
                "podium_probability": user_entry["podium_probability"].replace("%", ""),
                "position_text": (
                    "Likely to WIN the race!" if pos == 1 else
                    "Likely to finish 2nd!" if pos == 2 else
                    "Likely to finish 3rd!" if pos == 3 else
                    "Still likely to score points (Top 10 finish)" if pos <= 6 else
                    "Borderline points finish" if pos <= 10 else
                    "Likely to finish outside the points"
                )
            })

    return render(request, "index.html", context)

# ======================================================
# HELPERS (UNCHANGED)
# ======================================================

def parse_user_lap_time(user_input):
    try:
        val = float(user_input)
        s = str(user_input).strip()

        if "." in s and 1.0 <= val <= 5.59:
            m, sec = s.split(".", 1)
            sec = int(sec)
            if sec < 60:
                return int(m) * 60 + sec

        return val
    except:
        return float(user_input)

def format_lap_time(seconds):
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"
