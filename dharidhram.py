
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
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 Iris & Botanical Species Classifier Workbench")



# ======================================
# LOAD MODELS
# ======================================

@st.cache_resource
def load_models():

    knn = joblib.load("knn_model.pkl")
    nb = joblib.load("nb_model.pkl")
    dt = joblib.load("dt_model.pkl")

    return {
        "KNN": knn,
        "Naive Bayes": nb,
        "Decision Tree": dt
    }


models = load_models()


# ======================================
# LOAD IRIS DATASET
# ======================================

@st.cache_data
def load_dataset():

    columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species"
    ]

    data = pd.read_csv(
        "bezdekris.data",
        header=None,
        names=columns,
        skipinitialspace=True
    )

    data["species"] = data["species"].str.strip()

    return data


data = load_dataset()

features = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width"
]

X = data[features]
y = data["species"]


# ======================================
# TRAIN TEST SPLIT
# ======================================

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

st.sidebar.title("🌼 Flower Measurements")

st.sidebar.write("Enter the flower measurements below.")

sepal_length = st.sidebar.number_input(
    "Sepal Length (cm)",
    min_value=0.0,
    value=5.1,
    step=0.1
)

sepal_width = st.sidebar.number_input(
    "Sepal Width (cm)",
    min_value=0.0,
    value=3.5,
    step=0.1
)

petal_length = st.sidebar.number_input(
    "Petal Length (cm)",
    min_value=0.0,
    value=1.4,
    step=0.1
)

petal_width = st.sidebar.number_input(
    "Petal Width (cm)",
    min_value=0.0,
    value=0.2,
    step=0.1
)


model_choice = st.sidebar.selectbox(
    "Select Machine Learning Model",
    ["KNN", "Naive Bayes", "Decision Tree"]
)

model = models[model_choice]

predict_btn = st.sidebar.button(
    "🌸 Predict Species",
    use_container_width=True
)


# ======================================
# PREDICTION RESULT
# ======================================

st.subheader("🌼 Prediction Result")

if predict_btn:

    sample = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=features
    )

    prediction = model.predict(sample)

    st.success("Prediction Completed Successfully!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="🌸 Flower Name",
            value=prediction[0]
        )

    with col2:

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

st.divider()

st.subheader("📊 Accuracy Comparison")

accuracies = {}

for name, clf in models.items():

    predictions = clf.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    accuracies[name] = accuracy * 100


fig, ax = plt.subplots(figsize=(9, 4))

bars = ax.bar(
    accuracies.keys(),
    accuracies.values()
)

ax.set_title("Accuracy Comparison of ML Models")
ax.set_xlabel("Machine Learning Algorithms")
ax.set_ylabel("Accuracy (%)")

ax.set_ylim(0, 105)

for bar in bars:

    height = bar.get_height()

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center",
        fontsize=10
    )

ax.grid(axis="y", alpha=0.3)

st.pyplot(fig)

plt.close(fig)


# ======================================
# CONFUSION MATRIX
# ======================================

st.divider()

st.subheader("📌 Confusion Matrix")

selected_model = models[model_choice]

y_pred = selected_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=selected_model.classes_
)

fig, ax = plt.subplots(figsize=(7, 5))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=selected_model.classes_
)

display.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False,
    values_format="d"
)

ax.set_title(f"{model_choice} Confusion Matrix")

plt.xticks(rotation=20)

st.pyplot(fig)

plt.close(fig)


# ======================================
# DECISION BOUNDARY
# ======================================

st.divider()

st.subheader("🎯 Decision Boundary Plot")

st.write(
    "This graph shows how the selected model "
    "classifies Iris flowers using Petal Length "
    "and Petal Width."
)

selected_model = models[model_choice]

# Create coordinate ranges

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


# Create grid dataset

grid = pd.DataFrame({

    "sepal_length": np.full(
        xx.ravel().shape,
        sepal_length_mean
    ),

    "sepal_width": np.full(
        xx.ravel().shape,
        sepal_width_mean
    ),

    "petal_length": xx.ravel(),

    "petal_width": yy.ravel()

})


# Predict grid points

Z = selected_model.predict(grid)

Z = pd.Categorical(
    Z,
    categories=selected_model.classes_
).codes

Z = Z.reshape(xx.shape)


# Plot decision boundary

fig, ax = plt.subplots(figsize=(9, 5))

ax.contourf(
    xx,
    yy,
    Z,
    alpha=0.35,
    cmap="viridis"
)


# Plot actual flower samples

scatter = ax.scatter(
    X_test["petal_length"],
    X_test["petal_width"],
    c=pd.Categorical(
        y_test,
        categories=selected_model.classes_
    ).codes,
    cmap="viridis",
    edgecolors="black",
    s=50
)

ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")

ax.set_title(
    f"{model_choice} Decision Boundary"
)

ax.grid(alpha=0.2)

st.pyplot(fig)

plt.close(fig)



