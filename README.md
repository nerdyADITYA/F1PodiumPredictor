# F1 Podium Predictor 🏎️🏆

A machine learning-powered Django web application that predicts Formula 1 race outcomes, including podium finishes and final positions, based on various race parameters.

## 🎯 Project Overview

The F1 Podium Predictor uses historical F1 data from the 2024 season to train machine learning models that can predict:
- **Individual Driver Performance**: Podium probability and predicted finishing position
- **Full Race Predictions**: Complete race standings with unique positions for all drivers
- **Real-time Analysis**: Interactive predictions based on user-defined race conditions

## 🏗️ Architecture

### **Technology Stack**
- **Backend**: Django 5.2.4 (Python web framework)
- **Machine Learning**: scikit-learn
  - RandomForestClassifier (Podium Yes/No prediction)
  - RandomForestRegressor (Final position prediction)
  - StandardScaler (Feature normalization)
- **Data Processing**: pandas, numpy
- **Frontend**: HTML templates with Django templating engine
- **Development Server**: Django development server

### **Key Components**
- **Data Model**: Historical F1 2024 race data (`F1_2024.csv`)
- **Prediction Engine**: Dual-model ML system for classification and regression
- **Web Interface**: User-friendly form for inputting race parameters
- **Results Display**: Individual predictions + full race table with rankings

### **🤖 Dual Machine Learning Model Architecture**

We implemented two separate machine learning models to address different aspects of F1 race prediction:

#### **Model 1: RandomForestClassifier (Podium Prediction)**
- **Purpose**: Binary classification - Will the driver finish on the podium (Yes/No)?
- **Target Variable**: `Podium` (1 = Top 3 finish, 0 = 4th place or lower)
- **Output**: Binary prediction + probability percentage
- **Why Classification**: Podium finish is a categorical outcome with clear business value in F1

#### **Model 2: RandomForestRegressor (Position Prediction)**  
- **Purpose**: Continuous prediction - What specific position will the driver finish?
- **Target Variable**: `FinalPosition` (1st, 2nd, 3rd... 20th)
- **Output**: Numerical position (1.0, 2.3, 15.7, etc.)
- **Why Regression**: Final position is a continuous numerical value requiring regression

#### **🎯 Why Two Models Instead of One?**

**1. Different Problem Types**
```python
# Classification Problem (Discrete Categories)
Podium: [Yes, No] → Binary outcome

# Regression Problem (Continuous Values)  
Position: [1.0, 2.0, 3.0... 20.0] → Numerical outcome
```

**2. Enhanced Prediction Accuracy**
- **Specialized Models**: Each model is optimized for its specific prediction type
- **Better Performance**: Classification models excel at Yes/No decisions, regression models excel at numerical predictions
- **Cross-Validation**: Two independent predictions provide confidence validation

**3. Business Requirements**
- **Podium Focus**: F1 fans care specifically about podium finishes (P1-P3)
- **Position Granularity**: Detailed position predictions for complete race analysis
- **Probability Insights**: Classification provides probability percentages for decision-making

**4. Model Complementarity**
```python
# Example Scenario
Classifier: "70% chance of podium finish"
Regressor: "Predicted position: 2.3"
Result: "Strong podium candidate, likely P2-P3"
```

#### **🔧 Implementation Strategy**

```python
# Train both models on the same features
features = ["QualiPosition", "AvgLapTime", "FastestLap", 
           "PitStops", "TyreStints", "WeatherTemp", "Rainfall", "DidNotFinish"]

# Classification Model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_podium)  # Binary target: [0, 1]

# Regression Model  
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(X_train, y_position)  # Continuous target: [1.0, 2.0... 20.0]
```

#### **⚠️ Challenge Identified**
During development, we discovered that the two models could produce **contradictory results**:
- Classifier: "No podium" (Position 4+)
- Regressor: "Position 2" (Definite podium)

**Solution**: We implemented **position-based podium logic** to ensure consistency:
```python
# Logical consistency enforcement
if predicted_position <= 3:
    podium_result = "Yes"  # Override classifier if position is P1-P3
else:
    podium_result = "No"   # Override classifier if position is P4+
```

This dual-model approach provides **comprehensive race analysis** while maintaining **logical consistency** between predictions.

## 📊 Features

### **Input Parameters**
- Driver Name (dropdown selection)
- Qualifying Position
- Average Lap Time (supports M.SS format, e.g., "1.25" = 1:25)
- Fastest Lap Time
- Number of Pit Stops
- Tyre Stints
- Weather Temperature
- Rainfall (0 or 1)
- Did Not Finish (0 or 1)

### **Prediction Outputs**
- **Podium Prediction**: Yes/No with probability percentage
- **Final Position**: Predicted race finishing position (1st, 2nd, 3rd, etc.)
- **Full Race Table**: Complete standings for all drivers in selected race
- **Contextual Messages**: Descriptive text based on predicted performance

## 🚨 Major Problems Solved

During development, we encountered and resolved several critical issues that significantly improved the application's reliability and user experience.

---

### **Problem 1: IndexError - List Index Out of Range**

#### **🔍 Issue Description**
```
IndexError at / line 125, in index
list index out of range
```

#### **Root Cause**
When filtering DataFrames for specific races, the resulting DataFrame retained original indices (e.g., [1, 3, 5]) while prediction arrays had sequential indices (e.g., [0, 1, 2]). This caused index mismatches when accessing prediction results.

**Problematic Code:**
```python
race_df = df[df['Event'] == selected_race].copy()  # Indices: [1, 3, 5]
all_position_preds = reg.predict(all_scaled_reg)   # Indices: [0, 1, 2]

for i, row in race_df.iterrows():
    position = all_position_preds[i]  # ❌ IndexError: i=3 but array only has [0,1,2]
```

#### **✅ Solution**
1. **Reset DataFrame indices** after filtering
2. **Use enumerate()** to get sequential indices for array access

**Fixed Code:**
```python
race_df = df[df['Event'] == selected_race].copy()
race_df.reset_index(drop=True, inplace=True)  # ✅ Reset indices

for idx, (i, row) in enumerate(race_df.iterrows()):
    position = all_position_preds[idx]  # ✅ Use sequential idx
```

---

### **Problem 2: Inconsistent Position Predictions**

#### **🔍 Issue Description**
Individual driver prediction showed different position than the same driver in the race table:
- **Individual Prediction**: VER - Position 3
- **Race Table**: VER - Position 1

#### **Root Cause**
Two different data sources were being used:
- **Individual prediction**: User's custom input data
- **Race table**: Original historical CSV data for the same driver

This created a scenario where the same driver had different predicted positions because different input parameters were being used.

#### **✅ Solution**
**Unified Data Source**: When user provides custom input, replace that driver's data in the race table with user input.

```python
# Replace driver's historical data with user input
if user_prediction_data:
    driver_mask = race_df['Driver'] == user_prediction_data['driver_name']
    if driver_mask.any():
        driver_index = race_df[driver_mask].index[0]
        all_features.iloc[driver_index] = user_prediction_data['user_features']
```

**Result**: Both individual and race table predictions now use the same data, ensuring consistency.

---

### **Problem 3: Duplicate Predicted Positions**

#### **🔍 Issue Description**
Multiple drivers showed the same predicted position:
- NOR: P3
- PIA: P3  
- LEC: P3
- VER: P3

This is impossible in a real race where each position must be unique.

#### **Root Cause**
The system was rounding raw prediction scores to integers, causing multiple drivers to get the same position.

**Problematic Code:**
```python
predicted_position = max(1, round(raw_prediction))  # ❌ Multiple drivers get same position
```

#### **✅ Solution**
**Ranking-Based Position Assignment**: Use raw prediction scores for ranking, then assign sequential unique positions.

```python
# Sort by raw prediction scores (lower = better position)
race_predictions.sort(key=lambda x: x['raw_prediction'])

# Assign unique sequential positions
for idx, prediction in enumerate(race_predictions):
    prediction['predicted_position'] = idx + 1  # ✅ Positions: 1, 2, 3, 4, 5...
```

**Result**: Each driver gets a unique finishing position (P1, P2, P3, P4, P5...).

---

### **Problem 4: Illogical Podium-Position Contradictions**

#### **🔍 Issue Description**
Driver predicted to finish P2 (2nd place) but showed:
- **Podium**: No ❌
- **Podium Probability**: 38.0% ❌

This is illogical because P2 is definitely a podium position!

#### **Root Cause**
Two separate ML models were making independent predictions:
1. **RandomForestClassifier**: Podium Yes/No prediction
2. **RandomForestRegressor**: Final position prediction

These models could contradict each other, creating impossible scenarios.

#### **✅ Solution**
**Position-Based Podium Logic**: Make podium determination based on predicted position.

```python
# Determine podium based on position (P1, P2, P3 = podium)
is_podium = predicted_position <= 3
prediction['podium'] = 'Yes' if is_podium else 'No'

# Adjust probability for consistency
if is_podium and original_probability < 50.0:
    # Boost probability for podium positions
    prediction['podium_probability'] = f"{max(original_probability, 75.0):.1f}%"
elif not is_podium and original_probability > 50.0:
    # Lower probability for non-podium positions
    prediction['podium_probability'] = f"{min(original_probability, 25.0):.1f}%"
```

**Result**: P1, P2, P3 → Podium "Yes" + High probability | P4+ → Podium "No" + Low probability

---

### **Problem 5: Incorrect Lap Time Display Format**

#### **🔍 Issue Description**
User input format didn't match display format:
- **User Input**: "1.25" (meaning 1 minute 25 seconds)
- **System Display**: "0:01.250" (interpreting as 1.25 seconds total)

#### **Root Cause**
Direct float conversion without considering user's intended format:

```python
avg_lap = float(request.POST.get('avg_lap'))  # ❌ 1.25 becomes 1.25 seconds
```

#### **✅ Solution**
**Smart Input Parsing**: Created intelligent parsing function to handle user's M.SS format.

```python
def parse_user_lap_time(user_input):
    time_value = float(user_input)
    str_input = str(user_input).strip()
    
    # If input could be M.SS format (1.00-5.59)
    if '.' in str_input and 1.0 <= time_value <= 5.59:
        minutes_str, seconds_str = str_input.split('.', 1)
        minutes = int(minutes_str)
        seconds = int(seconds_str)
        
        if seconds < 60:  # Valid seconds part
            return minutes * 60 + seconds  # Convert to total seconds
    
    return time_value  # Treat as total seconds

# Usage
avg_lap = parse_user_lap_time(request.POST.get('avg_lap'))  # ✅ Smart parsing
```

**Results**:
- **"1.25"** → 85 seconds → **"1:25.000"** ✅
- **"1.30"** → 90 seconds → **"1:30.000"** ✅
- **"75.5"** → 75.5 seconds → **"1:15.500"** ✅

---

## 🚀 Getting Started

### **Prerequisites**
- Python 3.8+
- Django 5.2.4
- scikit-learn
- pandas
- numpy

### **Installation**

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd F1PodiumPredictor
   ```

2. **Install dependencies**
   ```bash
   pip install django scikit-learn pandas numpy
   ```

3. **Run the development server**
   ```bash
   python manage.py runserver
   ```

4. **Access the application**
   ```
   http://127.0.0.1:8000/
   ```

### **Usage**

1. **Select a race** from the dropdown (defaults to first available race)
2. **Choose a driver** from the dropdown
3. **Enter race parameters**:
   - Qualifying position (integer)
   - Lap times in M.SS format (e.g., "1.25" for 1:25.000)
   - Pit stops, tyre stints, temperature, weather conditions
4. **Submit** to get predictions
5. **View results**: Individual prediction + full race table with updated standings

## 📁 Project Structure

```
F1PodiumPredictor/
├── F1PodiumPredictor/          # Django project settings
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
├── podium/                     # Main Django app
│   ├── models.py              # Data models
│   ├── views.py               # Core prediction logic
│   ├── F1_2024.csv           # Historical race data
│   └── templates/            # HTML templates
├── manage.py                  # Django management script
└── README.md                 # This file
```

## 🔮 Model Performance

- **Model Accuracy**: Displayed on the main page (calculated using test set)
- **Features Used**: 8 key parameters affecting race performance
- **Training Data**: Complete 2024 F1 season historical results
- **Prediction Method**: Ensemble approach using Random Forest algorithms

## 🛠️ Technical Improvements Made

1. **Error Handling**: Robust index management for DataFrame operations
2. **Data Consistency**: Unified data sources for consistent predictions
3. **Logical Validation**: Position-based podium determination
4. **User Experience**: Intuitive lap time input format
5. **Performance Optimization**: Efficient ranking and sorting algorithms
6. **Code Reliability**: Comprehensive edge case handling

## 🤝 Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🎉 Acknowledgments

- Formula 1 for providing the inspiration and data structure
- scikit-learn community for excellent machine learning tools
- Django framework for robust web development capabilities

---

**Built with ❤️ for F1 enthusiasts and data science lovers!** 🏁
