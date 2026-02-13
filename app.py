import streamlit as st
import pandas as pd
import joblib

# Title
st.title("Breast Cancer Classification App")

# Upload file (THIS MUST COME BEFORE IF)
uploaded_file = st.file_uploader("Upload wdbc.data.csv", type=["csv"])

# Model selection
model_name = st.selectbox(
    "Select Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest",
        "XGBoost"
    ]
)

# Feature column names
feature_columns = [
    "radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean",
    "compactness_mean","concavity_mean","concave_points_mean","symmetry_mean","fractal_dimension_mean",
    "radius_se","texture_se","perimeter_se","area_se","smoothness_se",
    "compactness_se","concavity_se","concave_points_se","symmetry_se","fractal_dimension_se",
    "radius_worst","texture_worst","perimeter_worst","area_worst","smoothness_worst",
    "compactness_worst","concavity_worst","concave_points_worst","symmetry_worst","fractal_dimension_worst"
]

# This runs only after file upload
if uploaded_file is not None:

    raw_df = pd.read_csv(uploaded_file, header=None)

    st.write("Raw Data:")
    st.write(raw_df.head())

    # Take last 30 columns
    X = raw_df.iloc[:, -30:]

    X.columns = feature_columns

    X = X.astype(float)

    scaler = joblib.load("models/scaler.pkl")

    model = joblib.load(f"models/{model_name}.pkl")

    X_scaled = scaler.transform(X)

    predictions = model.predict(X_scaled)

    st.write("Predictions:")
    st.write(predictions)

    results = pd.read_csv("models/model_results.csv")

    st.write("Model Metrics:")
    st.write(results)
