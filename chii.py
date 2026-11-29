import streamlit as st
import numpy as np
import joblib

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="Iris Classifier Workbench",
    layout="wide"
)

st.title("🌸 Iris & Botanical Species Classifier Workbench")

# ======================================
# LOAD MODELS
# ======================================

knn = joblib.load("knn_model.pkl")
nb = joblib.load("nb_model.pkl")
dt = joblib.load("dt_model.pkl")

# ======================================
# SIDEBAR
# ======================================

st.sidebar.header("Flower Measurements")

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
    "Model Selection",
    ["KNN", "Naive Bayes", "Decision Tree"]
)

# Select model

if model_choice == "KNN":
    model = knn
elif model_choice == "Naive Bayes":
    model = nb
else:
    model = dt

predict_btn = st.sidebar.button("Predict Species")

# ======================================
# PREDICTION RESULT
# ======================================

st.subheader("🌼 Prediction Result")

if predict_btn:

    sample = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(sample)

    st.metric(
        label="🌸 Flower Name",
        value=prediction[0]
    )

# ======================================
# ACCURACY COMPARISON
# ======================================

st.subheader("📊 Accuracy Comparison")

st.info(
    "Add accuracy comparison chart here"
)

# ======================================
# CONFUSION MATRIX
# ======================================

st.subheader("📌 Confusion Matrix")

st.info(
    "Add confusion matrix plot here"
)

# ======================================
# DECISION BOUNDARY
# ======================================

st.subheader("🎯 Decision Boundary Plot")

st.info(
    "Add decision boundary graph here"
)