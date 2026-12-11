
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("Titanic Passenger Survival Prediction")
st.write("Enter passenger details to estimate survival probability.")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Gender", ["female", "male"])
age = st.slider("Passenger Age", 1, 80, 30)
fare = st.slider("Ticket Fare", 0.0, 500.0, 30.0)

if st.button("Predict Survival"):
    model = load_model()
    sex_value = 1 if sex == "female" else 0

    input_data = pd.DataFrame(
        [[pclass, sex_value, age, fare]],
        columns=FEATURES
    )

    probability = model.predict_proba(input_data)[0][1]

    st.metric("Estimated Survival Probability", f"{probability:.0%}")
    st.caption("Educational prediction using historical Titanic data.")
