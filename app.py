def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>",
                    unsafe_allow_html=True)

local_css("styles/style.css")
import streamlit as st
import pandas as pd
from datetime import datetime
import joblib
import numpy as np

model = joblib.load("diabetes_model.pkl")

st.set_page_config(
    page_title="Diabetes Risk Assessment",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Diabetes Risk Assessment System")
st.write("A machine learning based web app to predict diabetes risk.")

st.sidebar.title("Project Details")
st.sidebar.info("""
**Internship Project**  
Diabetes Risk Assessment System

**Technology Used**
- Python
- Machine Learning
- Streamlit
- Random Forest
""")

st.sidebar.warning("Educational purpose only. Not a medical diagnosis.")

def bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 25:
        return "Normal weight"
    elif bmi < 30:
        return "Overweight"
    else:
        return "Obese"

st.subheader("👤 Enter Patient Health Details")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 0)
    glucose = st.number_input("Glucose Level", 0, 300, 100)
    blood_pressure = st.number_input("Blood Pressure", 0, 200, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin Level", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 25)

st.markdown("---")

if st.button("🔍 Check Diabetes Risk"):
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]])

    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)

    risk_percentage = probability[0][1] * 100
    bmi_status = bmi_category(bmi)

    history_data = {
        "Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "BMI_Category": bmi_status,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
        "Risk_Percentage": round(risk_percentage, 2),
        "Prediction": "High Risk" 
        if prediction[0] == 1 
        else "Low Risk"
    }

    history_df = pd.DataFrame([history_data])

    try:
        old_history = pd.read_csv("prediction_history.csv")
        updated_history = pd.concat([old_history, history_df], ignore_index=True)
    except FileNotFoundError:
        updated_history = history_df

    updated_history.to_csv("prediction_history.csv", index=False)

    st.subheader("📊 Prediction Result")

    col3, col4 = st.columns(2)

    with col3:
        st.metric("Diabetes Risk Score", f"{risk_percentage:.2f}%")

    with col4:
        st.metric("BMI Category", bmi_status)

    st.progress(int(risk_percentage))

    st.subheader("📋 Patient Summary")

    summary_data = {
        "Health Detail": [
            "Age",
            "Glucose Level",
            "Blood Pressure",
            "BMI",
            "BMI Category",
            "Insulin Level",
            "Risk Score",
            "Final Result"
        ],
        "Value": [
            f"{age} years",
            f"{glucose} mg/dL",
            f"{blood_pressure} mmHg",
            bmi,
            bmi_status,
            insulin,
            f"{risk_percentage:.2f}%",
            "High Risk" if prediction[0] == 1 else "Low Risk"
        ]
    }

    summary_df = pd.DataFrame(summary_data)
    st.table(summary_df)

    if prediction[0] == 1:
        st.error("⚠️ High Diabetes Risk Detected")
        st.write("Please consult a doctor for proper medical testing and advice.")
    else:
        st.success("✅ Low Diabetes Risk Detected")
        st.write("Maintain a healthy lifestyle and continue regular checkups.")

    st.subheader("📊 Health Parameters Overview")

    chart_data = pd.DataFrame({
        "Parameter": ["Glucose", "Blood Pressure", "BMI", "Age"],
        "Value": [glucose, blood_pressure, bmi, age]
    })

    st.bar_chart(chart_data.set_index("Parameter"))

    st.subheader("💡 Health Recommendations")

    if risk_percentage >= 70:
        st.write("""
        - Consult a doctor for HbA1c and fasting blood sugar tests.
        - Reduce sugary foods and sweet drinks.
        - Walk at least 30 minutes daily.
        - Maintain a healthy weight.
        - Monitor glucose levels regularly.
        """)
    elif risk_percentage >= 40:
        st.write("""
        - Follow a balanced diet.
        - Exercise regularly.
        - Avoid excess sweets and junk food.
        - Check blood sugar occasionally.
        """)
    else:
        st.write("""
        - Continue a healthy lifestyle.
        - Eat fiber-rich food.
        - Stay physically active.
        - Go for regular health checkups.
        """)

st.markdown("---")
st.subheader("📁 Prediction History")

try:
    history = pd.read_csv("prediction_history.csv")
    st.dataframe(history)
except FileNotFoundError:
    st.info("No prediction history available yet.")

st.caption("Developed as an internship machine learning project.")