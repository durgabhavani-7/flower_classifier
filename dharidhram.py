
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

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
# LOAD DATASET
# ======================================

data = pd.read_csv("iris.csv")

features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

X = data[features]
y = data["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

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

models = {
    "KNN": knn,
    "Naive Bayes": nb,
    "Decision Tree": dt
}

model = models[model_choice]

predict_btn = st.sidebar.button("Predict Species")

# ======================================
# PREDICTION RESULT
# ======================================

st.subheader("🌼 Prediction Result")

if predict_btn:

    sample = pd.DataFrame([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]], columns=features)

    prediction = model.predict(sample)

    st.metric(
        label="🌸 Flower Name",
        value=prediction[0]
    )

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(sample)
        confidence = np.max(probabilities) * 100

        st.metric(
            label="🎯 Confidence Level",
            value=f"{confidence:.2f}%"
        )

# ======================================
# ACCURACY COMPARISON
# ======================================

st.subheader("📊 Accuracy Comparison")

accuracies = {}

for name, clf in models.items():

    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    accuracies[name] = accuracy * 100

fig, ax = plt.subplots(figsize=(8, 4))

bars = ax.bar(
    accuracies.keys(),
    accuracies.values()
)

ax.set_xlabel("Machine Learning Models")
ax.set_ylabel("Accuracy (%)")
ax.set_title("Accuracy Comparison of Three Models")
ax.set_ylim(0, 105)

for bar in bars:

    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

st.pyplot(fig)
plt.close(fig)

# ======================================
# CONFUSION MATRIX
# ======================================

st.subheader("📌 Confusion Matrix")

selected_model = models[model_choice]

y_pred = selected_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=selected_model.classes_
)

fig, ax = plt.subplots(figsize=(6, 4))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=selected_model.classes_
)

display.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

ax.set_title(f"{model_choice} Confusion Matrix")

st.pyplot(fig)
plt.close(fig)

# ======================================
# DECISION BOUNDARY
# ======================================

st.subheader("🎯 Decision Boundary Plot")

selected_model = models[model_choice]

x_min = X["petal_length"].min() - 0.5
x_max = X["petal_length"].max() + 0.5

y_min = X["petal_width"].min() - 0.5
y_max = X["petal_width"].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

# Keep sepal measurements constant

sepal_length_mean = X["sepal_length"].mean()
sepal_width_mean = X["sepal_width"].mean()

grid = pd.DataFrame({

    "sepal_length": np.full(xx.ravel().shape, sepal_length_mean),

    "sepal_width": np.full(xx.ravel().shape, sepal_width_mean),

    "petal_length": xx.ravel(),

    "petal_width": yy.ravel()

})

# Predict species for grid points

Z = selected_model.predict(grid)

Z = pd.Categorical(
    Z,
    categories=selected_model.classes_
).codes

Z = Z.reshape(xx.shape)

# Plot decision boundary

fig, ax = plt.subplots(figsize=(8, 5))

ax.contourf(
    xx,
    yy,
    Z,
    alpha=0.3,
    cmap="viridis"
)

# Plot actual test data

ax.scatter(
    X_test["petal_length"],
    X_test["petal_width"],
    c=pd.Categorical(
        y_test,
        categories=selected_model.classes_
    ).codes,
    cmap="viridis",
    edgecolors="black"
)

ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")

ax.set_title(f"{model_choice} Decision Boundary")

st.pyplot(fig)
plt.close(fig)
