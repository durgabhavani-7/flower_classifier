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
    import pandas as pd
import matplotlib.pyplot as plt

accuracy_df = pd.DataFrame({
    "Model": ["KNN", "Naive Bayes", "Decision Tree"],
    "Accuracy": [1.00, 0.93, 0.93]
})

fig, ax = plt.subplots(figsize=(8,4))

bars = ax.bar(
    accuracy_df["Model"],
    accuracy_df["Accuracy"],
    color=["blue", "green", "orange"]
)

ax.set_title("Model Accuracy Comparison")
ax.set_ylabel("Accuracy")

st.pyplot(fig)
)

# ======================================
# CONFUSION MATRIX
# ======================================

st.subheader("📌 Confusion Matrix")

st.info(
    if model_choice == "KNN":
    y_pred = knn.predict(X_test)

elif model_choice == "Naive Bayes":
    y_pred = nb.predict(X_test)

else:
    y_pred = dt.predict(X_test)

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

st.pyplot(fig2)
)

# ======================================
# DECISION BOUNDARY
# ======================================

st.subheader("🎯 Decision Boundary Plot")

st.info(
    from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

X_db = data.iloc[:, [2, 3]].values
y_db = data.iloc[:, 4]

if model_choice == "KNN":
    boundary_model = KNeighborsClassifier(n_neighbors=3)

elif model_choice == "Naive Bayes":
    boundary_model = GaussianNB()

else:
    boundary_model = DecisionTreeClassifier(random_state=42)

boundary_model.fit(X_db, y_db)

x_min, x_max = X_db[:, 0].min()-1, X_db[:,0].max()+1
y_min, y_max = X_db[:, 1].min()-1, X_db[:,1].max()+1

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
    X_db[:,0],
    X_db[:,1],
    c=pd.factorize(y_db)[0],
    cmap="viridis"
)

ax3.set_xlabel("Petal Length")
ax3.set_ylabel("Petal Width")
ax3.set_title(f"{model_choice} Decision Boundary")

st.pyplot(fig3)
)
