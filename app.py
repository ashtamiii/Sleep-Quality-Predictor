import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("model/sleep_model.pkl")

st.set_page_config(page_title="Sleep Quality Predictor", layout="centered")

st.title("😴 Sleep Quality Predictor")
st.write("Predict your sleep quality based on lifestyle and health factors")

# Inputs
gender = st.selectbox("Gender", ["Male", "Female"])
age = st.number_input("Age", 10, 80, 25)
occupation = st.selectbox(
    "Occupation",
    ["Software Engineer", "Doctor", "Teacher", "Sales Representative", "Other"]
)

sleep_duration = st.number_input("Sleep Duration (hours)", 0.0, 12.0, 7.0)
physical_activity = st.slider("Physical Activity Level", 0, 100, 40)
stress = st.slider("Stress Level", 0, 10, 5)
bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese"])
heart_rate = st.number_input("Heart Rate", 50, 120, 75)
steps = st.number_input("Daily Steps", 0, 20000, 5000)
sleep_disorder = st.selectbox("Sleep Disorder", ["None", "Insomnia", "Sleep Apnea"])

# Manual encoding (must match training)
gender_map = {"Male": 1, "Female": 0}
bmi_map = {"Normal": 0, "Overweight": 1, "Obese": 2}
disorder_map = {"None": 0, "Insomnia": 1, "Sleep Apnea": 2}

occupation_map = {
    "Software Engineer": 3,
    "Doctor": 1,
    "Teacher": 4,
    "Sales Representative": 2,
    "Other": 0
}

if st.button("Predict Sleep Quality"):
    input_data = pd.DataFrame([[
        gender_map[gender],
        age,
        occupation_map[occupation],
        sleep_duration,
        physical_activity,
        stress,
        bmi_map[bmi],
        heart_rate,
        steps,
        disorder_map[sleep_disorder]
    ]], columns=[
        "Gender", "Age", "Occupation", "Sleep Duration",
        "Physical Activity Level", "Stress Level",
        "BMI Category", "Heart Rate", "Daily Steps", "Sleep Disorder"
    ])

    prediction = model.predict(input_data)[0]

    if prediction == 2:
        st.success("✅ Sleep Quality: GOOD")
    elif prediction == 1:
        st.warning("⚠️ Sleep Quality: AVERAGE")
    else:
        st.error("❌ Sleep Quality: POOR")

    st.subheader("💡 Personalized Tips")
    if sleep_duration < 6:
        st.write("- Try to increase sleep duration.")
    if stress > 7:
        st.write("- Reduce stress through meditation or relaxation.")
    if steps < 5000:
        st.write("- Increase daily physical activity.")
