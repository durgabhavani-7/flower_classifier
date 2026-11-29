import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

# ==========================================
# PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Iris & Botanical Species Classifier Workbench",
    layout="wide"
)

st.title("🌸 Iris & Botanical Species Classifier Workbench")

# ==========================================
# LOAD DATASET
# ==========================================

data = pd.read_csv("bezdekIris.data", header=None)

data.columns = [
    "Sepal Length",
    "Sepal Width",
    "Petal Length",
    "Petal Width",
    "Species"
]

X = data.iloc[:, :4]
y = data.iloc[:, 4]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==========================================
# LOAD SAVED MODELS
# ==========================================

knn = joblib.load("knn_model.pkl")
nb = joblib.load("nb_model.pkl")
dt = joblib.load("dt_model.pkl")

# ==========================================
# SIDEBAR INPUTS
# ==========================================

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
    "Select Model",
    ["KNN", "Naive Bayes", "Decision Tree"]
)

# ==========================================
# MODEL SELECTION
# ==========================================

if model_choice == "KNN":
    model = knn
elif model_choice == "Naive Bayes":
    model = nb
else:
    model = dt

# ==========================================
# PREDICTION RESULT
# ==========================================

st.subheader("🌼 Prediction Result")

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

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "🌸 Flower Name",
            prediction[0]
        )

    with col2:
        st.metric(
            "🎯 Confidence",
            f"{confidence:.2f}%"
        )

# ==========================================
# MODEL ACCURACY COMPARISON
# ==========================================

knn_pred = knn.predict(X_test)
nb_pred = nb.predict(X_test)
dt_pred = dt.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)
nb_acc = accuracy_score(y_test, nb_pred)
dt_acc = accuracy_score(y_test, dt_pred)

st.subheader("📊 Accuracy Comparison")

accuracy_df = pd.DataFrame({
    "Model": ["KNN", "Naive Bayes", "Decision Tree"],
    "Accuracy": [knn_acc, nb_acc, dt_acc]
})

fig1, ax1 = plt.subplots(figsize=(8,4))

bars = ax1.bar(
    accuracy_df["Model"],
    accuracy_df["Accuracy"],
    color=["blue", "green", "orange"]
)

ax1.set_ylim(0, 1.1)
ax1.set_ylabel("Accuracy")
ax1.set_title("Model Accuracy Comparison")

for bar in bars:
    yval = bar.get_height()
    ax1.text(
        bar.get_x() + bar.get_width()/2,
        yval + 0.02,
        f"{yval:.2f}",
        ha='center'
    )

st.pyplot(fig1)

# ==========================================
# CONFUSION MATRIX
# ==========================================

st.subheader("📌 Confusion Matrix")

if model_choice == "KNN":
    y_pred = knn_pred
elif model_choice == "Naive Bayes":
    y_pred = nb_pred
else:
    y_pred = dt_pred

cm = confusion_matrix(y_test, y_pred)

fig2, ax2 = plt.subplots(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    ax=ax2
)

ax2.set_title(f"{model_choice} Confusion Matrix")
ax2.set_xlabel("Predicted")
ax2.set_ylabel("Actual")

st.pyplot(fig2)

# ==========================================
# DECISION BOUNDARY
# ==========================================

st.subheader("🎯 Live Decision Boundary")

X_db = data.iloc[:, [2, 3]].values
y_db = data.iloc[:, 4]

if model_choice == "KNN":
    boundary_model = KNeighborsClassifier(n_neighbors=3)

elif model_choice == "Naive Bayes":
    boundary_model = GaussianNB()

else:
    boundary_model = DecisionTreeClassifier(random_state=42)

boundary_model.fit(X_db, y_db)

x_min, x_max = X_db[:, 0].min()-1, X_db[:, 0].max()+1
y_min, y_max = X_db[:, 1].min()-1, X_db[:, 1].max()+1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = boundary_model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = pd.factorize(Z)[0]
Z = Z.reshape(xx.shape)

fig3, ax3 = plt.subplots(figsize=(8,6))

ax3.contourf(
    xx,
    yy,
    Z,
    alpha=0.3,
    cmap="viridis"
)

ax3.scatter(
    X_db[:, 0],
    X_db[:, 1],
    c=pd.factorize(y_db)[0],
    cmap="viridis"
)

ax3.set_xlabel("Petal Length")
ax3.set_ylabel("Petal Width")
ax3.set_title(f"{model_choice} Decision Boundary")

st.pyplot(fig3)