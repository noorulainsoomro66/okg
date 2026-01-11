import streamlit as st
import numpy as np
import joblib
from sklearn.datasets import load_wine

# Load saved model and preprocessing objects
model = joblib.load("wine_model.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

# Load dataset (for feature names and ranges)
wine = load_wine()

st.title("🍷 Wine Class Prediction App")
st.write("Enter wine chemical properties to predict the wine class (0, 1, or 2).")

# Input fields for wine chemical properties
inputs = []
for feature in wine.feature_names:
    value = st.number_input(
        label=feature,
        min_value=float(np.min(wine.data)),
        max_value=float(np.max(wine.data))
    )
    inputs.append(value)

# Prediction button
if st.button("Predict Wine Class"):
    X = np.array(inputs).reshape(1, -1)
    X_scaled = scaler.transform(X)
    X_pca = pca.transform(X_scaled)
    prediction = model.predict(X_pca)[0]

    st.success(f"Predicted Wine Class: {prediction}")
