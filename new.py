
import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Iris Classification Dashboard",
    page_icon="🌸",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

st.title("🌸 Iris Flower Species Classification")
st.markdown("### Machine Learning Classification Dashboard")
st.write(
    "A comparative study of KNN, Naive Bayes "
    "and Decision Tree algorithms."
)

# ==========================================
# 2. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    columns = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
        "species"
    ]

    df = pd.read_csv(
        BASE_DIR / "bezdekIris.data",
        header=None,
        names=columns
    )

    df = df.dropna()

    df["species"] = df["species"].str.strip()

    return df


data = load_data()

X = data.drop("species", axis=1)
y = data["species"]

# ==========================================
# 3. LOAD SAVED MODELS
# ==========================================

@st.cache_resource
def load_models():

    models = {
        "KNN": joblib.load(BASE_DIR / "knn_model.pkl"),

        "Naive Bayes": joblib.load(BASE_DIR / "nb_model.pkl"),

        "Decision Tree": joblib.load(BASE_DIR / "dt_model.pkl")
    }

    return models


models = load_models()

# ==========================================
# 4. ACTUAL PROJECT ACCURACY
# ==========================================

accuracies = {
    "KNN": 100.0,
    "Naive Bayes": 93.333,
    "Decision Tree": 93.333
}

# ==========================================
# 5. DASHBOARD OVERVIEW
# ==========================================

st.divider()

st.subheader("📊 Project Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Samples", len(data))
c2.metric("Input Features", 4)
c3.metric("ML Algorithms", 3)
c4.metric("Flower Species", data["species"].nunique())

st.divider()

# ==========================================
# 6. MODEL ACCURACY COMPARISON
# ==========================================

st.subheader("📈 Model Accuracy Comparison")

accuracy_df = pd.DataFrame({
    "Model": list(accuracies.keys()),
    "Accuracy (%)": list(accuracies.values())
})

col1, col2 = st.columns([2, 1])

with col1:

    fig, ax = plt.subplots(figsize=(8, 4))

    bars = ax.bar(
        accuracy_df["Model"],
        accuracy_df["Accuracy (%)"]
    )

    ax.set_title("Accuracy of Machine Learning Models")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)

    for bar in bars:

        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 1,
            f"{height:.3f}%",
            ha="center"
        )

    st.pyplot(fig)
    plt.close(fig)

with col2:

    st.write("### Accuracy Results")

    for model_name, accuracy in accuracies.items():

        st.metric(
            model_name,
            f"{accuracy:.3f}%"
        )

    st.success("Best Model: KNN (100%)")

st.divider()

# ==========================================
# 7. LIVE FLOWER PREDICTION
# ==========================================

st.subheader("🌺 Live Flower Prediction")

st.write("Enter the four flower measurements in centimeters.")

selected_model = st.selectbox(
    "Select Classification Model",
    ["KNN", "Naive Bayes", "Decision Tree"]
)

col1, col2 = st.columns(2)

with col1:

    sepal_length = st.number_input(
        "Sepal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=5.1,
        step=0.1
    )

    sepal_width = st.number_input(
        "Sepal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=3.5,
        step=0.1
    )

with col2:

    petal_length = st.number_input(
        "Petal Length (cm)",
        min_value=0.0,
        max_value=10.0,
        value=1.4,
        step=0.1
    )

    petal_width = st.number_input(
        "Petal Width (cm)",
        min_value=0.0,
        max_value=10.0,
        value=0.2,
        step=0.1
    )

# ==========================================
# 8. PREDICT BUTTON
# ==========================================

if st.button(
    "🔍 Predict Flower Species",
    use_container_width=True
):

    input_data = pd.DataFrame(
        [[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]],
        columns=X.columns
    )

    model = models[selected_model]

    prediction = model.predict(input_data)[0]

    st.divider()

    st.subheader("🌸 Prediction Result")

    st.success(f"Predicted Species: {prediction}")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Model",
        selected_model
    )

    c2.metric(
        "Model Accuracy",
        f"{accuracies[selected_model]:.3f}%"
    )

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_data)[0]

        confidence = np.max(probabilities) * 100

        c3.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.write("### Species Probability")

        probability_df = pd.DataFrame({
            "Species": model.classes_,
            "Probability": probabilities * 100
        })

        st.bar_chart(
            probability_df.set_index("Species")
        )

    else:

        c3.metric(
            "Prediction Confidence",
            "Unavailable"
        )

st.divider()

# ==========================================
# 9. CONFUSION MATRIX
# ==========================================

st.subheader("🔲 Confusion Matrix")

st.write(
    "Evaluate the predictions of each saved model "
    "against the actual flower species."
)

# Evaluation split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

cm_model_name = st.selectbox(
    "Select Model for Confusion Matrix",
    ["KNN", "Naive Bayes", "Decision Tree"],
    key="confusion_model"
)

cm_model = models[cm_model_name]

cm_predictions = cm_model.predict(X_test)

labels = cm_model.classes_

cm = confusion_matrix(
    y_test,
    cm_predictions,
    labels=labels
)

fig, ax = plt.subplots(figsize=(7, 5))

im = ax.imshow(cm, cmap="Blues")

ax.set_title(f"{cm_model_name} Confusion Matrix")
ax.set_xlabel("Predicted Species")
ax.set_ylabel("Actual Species")

ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))

ax.set_xticklabels(labels, rotation=30)
ax.set_yticklabels(labels)

for i in range(len(labels)):
    for j in range(len(labels)):

        ax.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            color="black"
        )

fig.colorbar(im, ax=ax)

st.pyplot(fig)
plt.close(fig)

st.write(
    f"Test-set accuracy for this split: "
    f"{accuracy_score(y_test, cm_predictions) * 100:.2f}%"
)

st.divider()

# ==========================================
# 10. DECISION BOUNDARY GRAPH
# ==========================================

st.subheader("📍 Decision Boundary Visualization")

st.write(
    "Visualizing the classification regions using "
    "Petal Length and Petal Width."
)

boundary_model_name = st.selectbox(
    "Select Model for Decision Boundary",
    ["KNN", "Naive Bayes", "Decision Tree"],
    key="boundary_model"
)

boundary_model = models[boundary_model_name]

# Two selected features
x_min = X["petal_length"].min() - 0.5
x_max = X["petal_length"].max() + 0.5

y_min = X["petal_width"].min() - 0.5
y_max = X["petal_width"].max() + 0.5

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 150),
    np.linspace(y_min, y_max, 150)
)

# Other two features kept at their dataset means
grid = pd.DataFrame({
    "sepal_length": np.full(
        xx.size,
        X["sepal_length"].mean()
    ),

    "sepal_width": np.full(
        xx.size,
        X["sepal_width"].mean()
    ),

    "petal_length": xx.ravel(),

    "petal_width": yy.ravel()
})

Z = boundary_model.predict(grid)

class_mapping = {
    name: index
    for index, name in enumerate(boundary_model.classes_)
}

Z = np.array([
    class_mapping[value] for value in Z
]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(9, 6))

ax.contourf(
    xx,
    yy,
    Z,
    alpha=0.3,
    cmap="viridis"
)

# Actual flower observations
point_colors = [
    class_mapping[value] for value in y
]

scatter = ax.scatter(
    X["petal_length"],
    X["petal_width"],
    c=point_colors,
    cmap="viridis",
    edgecolors="black",
    s=45
)

ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")

ax.set_title(
    f"{boundary_model_name} Decision Boundary"
)

handles, _ = scatter.legend_elements()

ax.legend(
    handles,
    list(boundary_model.classes_),
    title="Actual Species"
)

st.pyplot(fig)
plt.close(fig)

st.divider()

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown(
    "### 🌸 Iris Flower Species Classification"
)

st.caption(
    "Developed using Python | Streamlit | "
    "NumPy | Pandas | Scikit-learn"
)
