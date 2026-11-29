import streamlit as st
import numpy as np
import joblib

# PAGE CONFIG
st.set_page_config(
    page_title="Iris & Botanical Species Classifier Workbench",
    layout="wide"
)

st.title("🌸 Iris & Botanical Species Classifier Workbench")

# LOAD MODELS
knn = joblib.load("knn_model.pkl")
nb = joblib.load("nb_model.pkl")
dt = joblib.load("dt_model.pkl")

# SIDEBAR
st.sidebar.header("Enter Flower Measurements")

sepal_length = st.sidebar.number_input(
    "Sepal Length",
    min_value=0.0,
    value=5.1,
    step=0.1
)

sepal_width = st.sidebar.number_input(
    "Sepal Width",
    min_value=0.0,
    value=3.5,
    step=0.1
)

petal_length = st.sidebar.number_input(
    "Petal Length",
    min_value=0.0,
    value=1.4,
    step=0.1
)

petal_width = st.sidebar.number_input(
    "Petal Width",
    min_value=0.0,
    value=0.2,
    step=0.1
)

model_choice = st.sidebar.selectbox(
    "Select Model",
    ["KNN", "Naive Bayes", "Decision Tree"]
)

# MODEL SELECTION
if model_choice == "KNN":
    model = knn
elif model_choice == "Naive Bayes":
    model = nb
else:
    model = dt

# PREDICTION
if st.sidebar.button("Predict Species"):

    sample = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(sample)

    try:
        probability = model.predict_proba(sample)
        confidence = np.max(probability) * 100
    except:
        confidence = 100

    st.subheader("🌼 Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Flower Name",
            prediction[0]
        )

    with col2:
        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    st.success(
        f"Predicted Flower: {prediction[0]}"
    )