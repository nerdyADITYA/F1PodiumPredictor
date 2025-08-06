from django.shortcuts import render
from .models import Driver
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import numpy as np

def index(request):
    context = {}
    # Get absolute path to CSV
    csv_path = os.path.join(os.path.dirname(__file__),'F1_2024.csv')
    csv_path = os.path.abspath(csv_path)
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    # Convert Rainfall to numeric for model training
    df['Rainfall'] = (df['Rainfall'] == 'TRUE').astype(int)

    features_cls = [
        "QualiPosition", "AvgLapTime", "FastestLap",
        "PitStops", "TyreStints", "WeatherTemp", "Rainfall", "DidNotFinish"
    ]
    X_cls = df[features_cls]
    y_cls = df["Podium"]
    X_reg = df[features_cls]
    y_reg = df["FinalPosition"]

    X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_cls = scaler.fit_transform(X_train_cls)
    X_test_cls = scaler.transform(X_test_cls)
    X_train_reg = scaler.fit_transform(X_train_reg)
    X_test_reg = scaler.transform(X_test_reg)

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train_cls, y_train_cls)
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_reg, y_train_reg)

    context['model_accuracy'] = clf.score(X_test_cls, y_test_cls) * 100
    
    # Get unique race names for dropdown
    race_names = sorted(df['Event'].unique().tolist())
    context['race_names'] = race_names
    
    # Get selected race from POST or GET request, default to first race
    selected_race = request.POST.get('race_name') or request.GET.get('race_name') or (race_names[0] if race_names else None)
    race_df = df[df['Event'] == selected_race].copy() if selected_race else df.copy()
    race_df.reset_index(drop=True, inplace=True)  # Reset index to avoid IndexError
    context['selected_race'] = selected_race
    
    # Store user prediction data for later processing
    user_prediction_data = None
    
    if request.method == 'POST' and request.POST.get('driver_name'):
        driver_name = request.POST.get('driver_name')
        quali = int(request.POST.get('quali'))
        avg_lap = parse_user_lap_time(request.POST.get('avg_lap'))
        fastest_lap = parse_user_lap_time(request.POST.get('fastest_lap'))
        pit_stops = int(request.POST.get('pit_stops'))
        tyre_stints = int(request.POST.get('tyre_stints'))
        temp = float(request.POST.get('temp'))
        rain = float(request.POST.get('rain'))
        dnf = int(request.POST.get('dnf', 0))
        race_name = request.POST.get('race_name')

        # Update race_df for the selected race
        race_df = df[df['Event'] == race_name].copy()
        race_df.reset_index(drop=True, inplace=True)
        context['selected_race'] = race_name

        user_features = [[
            quali, avg_lap, fastest_lap, pit_stops,
            tyre_stints, temp, rain, dnf
        ]]

        user_data_scaled_cls = scaler.transform(user_features)
        user_data_scaled_reg = scaler.transform(user_features)

        pred_podium = clf.predict(user_data_scaled_cls)[0]
        user_pred_position_raw = reg.predict(user_data_scaled_reg)[0]

        pred_prob = clf.predict_proba(user_data_scaled_cls)[0]
        podium_probability = pred_prob[1] * 100 if len(pred_prob) > 1 else 0

        # Store user prediction data for ranking later
        user_prediction_data = {
            'driver_name': driver_name,
            'raw_prediction': user_pred_position_raw,
            'pred_podium': pred_podium,
            'podium_probability': podium_probability,
            'user_features': user_features[0]  # Store the features for replacement
        }

    # Full race predictions for all drivers in selected event
    all_features = race_df[features_cls].copy()
    
    # If user made a prediction, replace that driver's data with user input
    if user_prediction_data:
        driver_mask = race_df['Driver'] == user_prediction_data['driver_name']
        if driver_mask.any():
            # Replace the driver's features with user input
            driver_index = race_df[driver_mask].index[0]
            all_features.iloc[driver_index] = user_prediction_data['user_features']
    
    all_scaled_cls = scaler.transform(all_features)
    all_scaled_reg = scaler.transform(all_features)
    all_podium_preds = clf.predict(all_scaled_cls)
    all_position_preds_raw = reg.predict(all_scaled_reg)  # Keep raw predictions for ranking
    all_podium_probs = clf.predict_proba(all_scaled_cls)

    # Create race predictions with raw scores for sorting
    race_predictions = []
    for idx, (i, row) in enumerate(race_df.iterrows()):
        # Check if this is the driver whose data was modified by user
        is_user_modified = (user_prediction_data and 
                            row['Driver'] == user_prediction_data['driver_name'])
        
        # Use user input data for display if available, otherwise use original CSV data
        if is_user_modified:
            display_quali = user_prediction_data['user_features'][0]
            display_avg_lap = format_lap_time(user_prediction_data['user_features'][1])
            display_fastest_lap = format_lap_time(user_prediction_data['user_features'][2])
        else:
            display_quali = int(row['QualiPosition'])
            display_avg_lap = format_lap_time(row['AvgLapTime'])
            display_fastest_lap = format_lap_time(row['FastestLap'])
        
        # Store original podium probability as numeric value for adjustment logic
        original_prob = all_podium_probs[idx][1] * 100 if len(all_podium_probs[idx]) > 1 else 0.0
        
        race_predictions.append({
            'driver_name': row['Driver'],
            'quali': display_quali,
            'avg_lap': display_avg_lap,
            'fastest_lap': display_fastest_lap,
            'raw_prediction': all_position_preds_raw[idx],  # Store raw prediction for ranking
            'podium': 'Yes' if all_podium_preds[idx] == 1 else 'No',  
            'podium_probability': f"{original_prob:.1f}%",
            'original_podium_prob': original_prob,  # Store for adjustment logic
            'is_user_modified': is_user_modified  # Flag to highlight in template if needed
        })
    
    # Sort original race predictions by raw prediction scores (lower score = better position)
    race_predictions.sort(key=lambda x: x['raw_prediction'])
    
    # Assign unique sequential positions based on ranking and determine podium
    for idx, prediction in enumerate(race_predictions):
        predicted_position = idx + 1  # Positions 1, 2, 3, etc.
        prediction['predicted_position'] = predicted_position
        
        # Make podium determination based on predicted position (P1, P2, P3 = podium)
        is_podium = predicted_position <= 3
        prediction['podium'] = 'Yes' if is_podium else 'No'
        
        # Adjust podium probability based on position consistency
        original_podium_prob = prediction.get('original_podium_prob', 0.0)
        if is_podium and original_podium_prob < 50.0:
            # If position says podium but probability was low, boost it
            prediction['podium_probability'] = f"{max(original_podium_prob, 75.0):.1f}%"
        elif not is_podium and original_podium_prob > 50.0:
            # If position says no podium but probability was high, lower it
            prediction['podium_probability'] = f"{min(original_podium_prob, 25.0):.1f}%"
        # Otherwise keep original probability
        
        del prediction['raw_prediction']  # Remove raw prediction from final output
        if 'original_podium_prob' in prediction:
            del prediction['original_podium_prob']
    
    # Set up user prediction context if available
    if user_prediction_data:
        # Find the user's driver in the race predictions to get their position
        user_final_position = None
        for prediction in race_predictions:
            if prediction['driver_name'] == user_prediction_data['driver_name']:
                user_final_position = prediction['predicted_position']
                break
        
        # Make individual prediction consistent with position-based logic
        position_based_podium = user_final_position <= 3
        original_prob = user_prediction_data['podium_probability']
        
        # Adjust probability for consistency
        if position_based_podium and original_prob < 50.0:
            adjusted_prob = max(original_prob, 75.0)
        elif not position_based_podium and original_prob > 50.0:
            adjusted_prob = min(original_prob, 25.0)
        else:
            adjusted_prob = original_prob
        
        context['driver_name'] = user_prediction_data['driver_name']
        context['pred_podium'] = 'Yes' if position_based_podium else 'No'
        context['pred_position'] = user_final_position
        context['podium_probability'] = f"{adjusted_prob:.1f}"

        if position_based_podium:
            if user_final_position == 1:
                context['position_text'] = "Likely to WIN the race!"
            elif user_final_position == 2:
                context['position_text'] = "Likely to finish 2nd!"
            elif user_final_position == 3:
                context['position_text'] = "Likely to finish 3rd!"
            else:
                context['position_text'] = "Likely to finish on the podium!"
        else:
            if user_final_position <= 6:
                context['position_text'] = "Still likely to score points (Top 10 finish)"
            elif user_final_position <= 10:
                context['position_text'] = "Borderline points finish"
            else:
                context['position_text'] = "Likely to finish outside the points"
    
    context['race_predictions'] = race_predictions

    return render(request, 'index.html', context)

def parse_user_lap_time(user_input):
    """
    Convert user input like "1.25" (meaning 1:25) to total seconds.
    Supports formats:
    - "1.25" -> 1 minute 25 seconds = 85.0 seconds
    - "1.30" -> 1 minute 30 seconds = 90.0 seconds
    - "75.5" -> 75.5 seconds (if already in seconds and > 60)
    - "45.123" -> 45.123 seconds (if < 60)
    """
    try:
        time_value = float(user_input)
        str_input = str(user_input).strip()
        
        # If input has decimal point and could be in M.SS format (typical F1 lap times are 1-3 minutes)
        if '.' in str_input and 1.0 <= time_value <= 5.59:
            # Split into integer and decimal parts
            minutes_str, seconds_str = str_input.split('.', 1)
            minutes = int(minutes_str)
            seconds = int(seconds_str)
            
            # Only interpret as M.SS if seconds part is reasonable (< 60)
            if seconds < 60:
                # Convert to total seconds: minutes * 60 + seconds
                total_seconds = minutes * 60 + seconds
                return total_seconds
        
        # Otherwise, treat as total seconds
        return time_value
        
    except (ValueError, TypeError):
        # If parsing fails, return the original value as float
        return float(user_input)

def format_lap_time(seconds):
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"
