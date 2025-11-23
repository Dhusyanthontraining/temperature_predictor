import streamlit as st
import numpy as np
import joblib

# Load model and transformer
model = joblib.load("xgb_model.pkl", mmap_mode='r')
poly = joblib.load("poly.pkl")

st.title("🌡️ Know the Temperature")

humidity = st.slider("Humidity (%)", 0, 100, 50)
wind_speed = st.slider("Wind Speed (km/h)", 0, 50, 10)
day_of_year = st.slider("Day of Year", 1, 365, 180)

X = np.array([[humidity, wind_speed, day_of_year]])
X_poly = poly.transform(X)
prediction = model.predict(X_poly)[0]

st.subheader(f"Predicted Temperature: {prediction:.2f} °C")
