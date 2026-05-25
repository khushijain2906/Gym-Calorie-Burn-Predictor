import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Calorie Predictor", page_icon="🔥", layout="centered")

st.title("🔥 Gym Calorie Burn Predictor")
st.write("Enter your details below to predict how many calories you'll burn.")

# ── Load model & fit scaler ──────────────────────────────────────────────────
@st.cache_resource
def load_model():
    df = pd.read_csv("gym_data.csv")
    df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1})
    df = pd.get_dummies(df, columns=["Workout_Type"])
    X = df.drop("Calories_Burned", axis=1)
    y = df["Calories_Burned"]
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    scaler.fit(X_train)
    model = joblib.load("linear_model.pkl")
    return model, scaler, X.columns.tolist()

model, scaler, feature_cols = load_model()

# ── Input Form ───────────────────────────────────────────────────────────────
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    age      = st.number_input("Age",                 min_value=18,   max_value=60,   value=25)
    gender   = st.selectbox("Gender",                 ["Male", "Female"])
    weight   = st.number_input("Weight (kg)",         min_value=40.0, max_value=130.0, value=70.0, step=0.5)
    height   = st.number_input("Height (m)",          min_value=1.40, max_value=2.10,  value=1.70, step=0.01)
    max_bpm  = st.number_input("Max BPM",             min_value=100,  max_value=220,  value=180)
    avg_bpm  = st.number_input("Avg BPM",             min_value=60,   max_value=200,  value=150)
    rest_bpm = st.number_input("Resting BPM",         min_value=40,   max_value=100,  value=65)

with col2:
    session  = st.number_input("Session Duration (hours)",    min_value=0.25, max_value=3.0,  value=1.0,  step=0.25)
    fat_pct  = st.number_input("Fat Percentage (%)",          min_value=5.0,  max_value=50.0, value=20.0, step=0.5)
    water    = st.number_input("Water Intake (liters)",       min_value=1.0,  max_value=5.0,  value=2.5,  step=0.1)
    freq     = st.selectbox("Workout Frequency (days/week)",  [2, 3, 4, 5], index=1)
    exp_lvl  = st.selectbox("Experience Level", [1, 2, 3],
                             format_func=lambda x: {1:"1 - Beginner", 2:"2 - Intermediate", 3:"3 - Advanced"}[x])
    workout  = st.selectbox("Workout Type",                   ["Cardio", "HIIT", "Strength", "Yoga"])

bmi = round(weight / (height ** 2), 2)
st.info(f"📐 Your BMI: **{bmi}**")

st.markdown("---")

# ── Predict ──────────────────────────────────────────────────────────────────
if st.button("🔥 Predict Calories Burned", use_container_width=True):
    row = {
        "Age":                            age,
        "Gender":                         0 if gender == "Male" else 1,
        "Weight (kg)":                    weight,
        "Height (m)":                     height,
        "Max_BPM":                        max_bpm,
        "Avg_BPM":                        avg_bpm,
        "Resting_BPM":                    rest_bpm,
        "Session_Duration (hours)":       session,
        "Fat_Percentage":                 fat_pct,
        "Water_Intake (liters)":          water,
        "Workout_Frequency (days/week)":  freq,
        "Experience_Level":               exp_lvl,
        "BMI":                            bmi,
        "Workout_Type_Cardio":            1 if workout == "Cardio"   else 0,
        "Workout_Type_HIIT":              1 if workout == "HIIT"     else 0,
        "Workout_Type_Strength":          1 if workout == "Strength" else 0,
        "Workout_Type_Yoga":              1 if workout == "Yoga"     else 0,
    }

    X_input  = pd.DataFrame([row])[feature_cols]
    X_scaled = scaler.transform(X_input)
    result   = max(100, round(model.predict(X_scaled)[0], 1))

    st.success(f"### 🔥 Predicted Calories Burned: **{int(result)} kcal**")

    if result < 600:
        st.info("💚 Low Intensity Session")
    elif result < 900:
        st.warning("💛 Moderate Intensity Session")
    elif result < 1200:
        st.warning("🟠 High Intensity Session")
    else:
        st.error("🔴 Very High Intensity Session")
