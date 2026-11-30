import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix, accuracy_score
from matplotlib.colors import ListedColormap
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

# ----------------------------------
# PAGE CONFIG
# ----------------------------------

st.set_page_config(
    page_title="Iris Classifier Dashboard",
    page_icon="🌸",
    layout="wide"
)

# ----------------------------------
# LOAD MODELS
# ----------------------------------

dt_model = joblib.load("dt_model.pkl")
knn_model = joblib.load("knn_model.pkl")
nb_model = joblib.load("nb_model.pkl")

# ----------------------------------
# LOAD DATA
# ----------------------------------

iris = load_iris()

X = iris.data
y = iris.target

feature_names = iris.feature_names
target_names = iris.target_names

# ----------------------------------
# TITLE
# ----------------------------------

st.title("🌸 Iris Flower Classifier Dashboard")
st.markdown("---")

# ==================================
# SIDEBAR INPUTS
# ==================================

st.sidebar.header("Enter Flower Measurements")

sepal_length = st.sidebar.slider(
    "Sepal Length",
    0.0,
    10.0,
    5.1,
    0.1
)

sepal_width = st.sidebar.slider(
    "Sepal Width",
    0.0,
    10.0,
    3.5,
    0.1
)

petal_length = st.sidebar.slider(
    "Petal Length",
    0.0,
    10.0,
    1.4,
    0.1
)

petal_width = st.sidebar.slider(
    "Petal Width",
    0.0,
    5.0,
    0.2,
    0.1
)

input_data = np.array([
    [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]
])

# ==================================
# ACCURACY SECTION
# ==================================

dt_acc = accuracy_score(y, dt_model.predict(X))
knn_acc = accuracy_score(y, knn_model.predict(X))
nb_acc = accuracy_score(y, nb_model.predict(X))

st.subheader("📊 Model Accuracy Comparison")

accuracy_df = pd.DataFrame({
    "Model": [
        "Decision Tree",
        "KNN",
        "Naive Bayes"
    ],
    "Accuracy": [
        dt_acc*100,
        knn_acc*100,
        nb_acc*100
    ]
})

st.dataframe(
    accuracy_df,
    use_container_width=True
)

fig_acc, ax = plt.subplots(figsize=(8,4))

sns.barplot(
    data=accuracy_df,
    x="Model",
    y="Accuracy",
    palette="viridis",
    ax=ax
)

ax.set_ylim(90,100)
ax.set_ylabel("Accuracy (%)")

st.pyplot(fig_acc)

# ==================================
# PREDICTION BUTTON
# ==================================

st.subheader("🔮 Live Prediction")

if st.button("Predict Flower"):

    dt_pred = dt_model.predict(input_data)[0]
    knn_pred = knn_model.predict(input_data)[0]
    nb_pred = nb_model.predict(input_data)[0]

    st.success("Prediction Generated Successfully")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Decision Tree",
            target_names[dt_pred]
        )

    with col2:
        st.metric(
            "KNN",
            target_names[knn_pred]
        )

    with col3:
        st.metric(
            "Naive Bayes",
            target_names[nb_pred]
        )

# ==================================
# CONFUSION MATRICES
# ==================================

st.markdown("---")
st.subheader("📌 Confusion Matrices")

models = {
    "Decision Tree": dt_model,
    "KNN": knn_model,
    "Naive Bayes": nb_model
}

for name, model in models.items():

    preds = model.predict(X)

    cm = confusion_matrix(y, preds)

    fig, ax = plt.subplots(figsize=(5,4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    st.pyplot(fig)

# ==================================
# DECISION BOUNDARY VISUALIZATION
# ==================================

st.markdown("---")
st.subheader("🎯 Decision Boundary Visualization")

# Use only 2 features
X_db = iris.data[:, [2, 3]]  # Petal Length, Petal Width
y_db = iris.target

model_choice = st.selectbox(
    "Select Model",
    ["Decision Tree", "KNN", "Naive Bayes"]
)

if model_choice == "Decision Tree":
    boundary_model = DecisionTreeClassifier(random_state=42)

elif model_choice == "KNN":
    boundary_model = KNeighborsClassifier(n_neighbors=5)

else:
    boundary_model = GaussianNB()

boundary_model.fit(X_db, y_db)

x_min, x_max = X_db[:, 0].min() - 1, X_db[:, 0].max() + 1
y_min, y_max = X_db[:, 1].min() - 1, X_db[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = boundary_model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

fig, ax = plt.subplots(figsize=(8, 6))

ax.contourf(
    xx,
    yy,
    Z,
    alpha=0.3,
    cmap=ListedColormap([
        "#FF9999",
        "#99FF99",
        "#9999FF"
    ])
)

scatter = ax.scatter(
    X_db[:, 0],
    X_db[:, 1],
    c=y_db,
    cmap=ListedColormap([
        "red",
        "green",
        "blue"
    ]),
    edgecolor="k",
    s=60
)

ax.set_title(f"{model_choice} Decision Boundary")
ax.set_xlabel("Petal Length (cm)")
ax.set_ylabel("Petal Width (cm)")

st.pyplot(fig)