import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

# Page
st.set_page_config(page_title="Student Performance", layout="centered")
st.title("Student Performance")

# Data
@st.cache_data
def load_data():
    return pd.read_csv("student_performance.csv")

df = load_data()

# Task selector
task = st.radio(
    "Task",
    ["Predict final_exam_score (regression)", "Predict pass_fail (classification)"],
    horizontal=False,
)

# FEATURES: assignments_submitted REMOVED
num_cols = [
    "age",
    "test1_score",
    "test2_score",
    "attendance_percentage",
    "study_hours_per_week",
]
cat_cols = ["gender", "class", "subject"]

# Target + model
if task.startswith("Predict final_exam_score"):
    target = "final_exam_score"
    model = LinearRegression()
else:
    target = "pass_fail"
    df[target] = df[target].astype(int)
    model = LogisticRegression(max_iter=300)

# Keep only columns that exist
num_cols = [c for c in num_cols if c in df.columns]
cat_cols = [c for c in cat_cols if c in df.columns]
features = num_cols + cat_cols

# Train pipeline
X = df[features].copy()
y = df[target].copy()

pre = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough",
)

pipe = Pipeline([("pre", pre), ("model", model)])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
pipe.fit(X_train, y_train)

# Evaluate
if target == "final_exam_score":
    preds = pipe.predict(X_test)
    rmse = (mean_squared_error(y_test, preds) ** 0.5)
    r2 = r2_score(y_test, preds)
    st.subheader("Regression metrics")
    st.metric("RMSE", f"{rmse:.2f}")
    st.metric("R²", f"{r2:.3f}")
else:
    acc = (pipe.predict(X_test) == y_test).mean()
    st.subheader("Classification metrics")
    st.metric("Accuracy", f"{acc:.3f}")

# ---------------- Single prediction (Age default added) ----------------
st.subheader("Single prediction")
with st.form("single_pred", enter_to_submit=True):
    row = {}

    # Integers: default 0, 0..100
    if "age" in num_cols:
        row["age"] = st.number_input("Age", min_value=0, max_value=100, value=0, step=1, format="%d")
    if "test1_score" in num_cols:
        row["test1_score"] = st.number_input("Test 1 Score", min_value=0, max_value=100, value=0, step=1, format="%d")
    if "test2_score" in num_cols:
        row["test2_score"] = st.number_input("Test 2 Score", min_value=0, max_value=100, value=0, step=1, format="%d")
    if "study_hours_per_week" in num_cols:
        row["study_hours_per_week"] = st.number_input("Study Hours/Week", min_value=0, max_value=100, value=0, step=1, format="%d")

    # Float: default 0.00, 0.00..100.00
    if "attendance_percentage" in num_cols:
        row["attendance_percentage"] = st.number_input(
            "Attendance (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1, format="%.2f"
        )

    # Required categorical fields
    missing_required = []
    for c in cat_cols:
        label = c.replace("_", " ").title()
        opts = sorted(map(str, df[c].dropna().unique().tolist())) if c in df.columns else []
        sel = st.selectbox(label, opts, index=None, placeholder=f"Select {label}…")
        row[c] = sel if sel is not None else ""
        if not row[c]:
            missing_required.append(label)

    submitted = st.form_submit_button("Predict")

# Block prediction until required categories are chosen
if submitted:
    if missing_required:
        st.error("Please select values for: " + ", ".join(missing_required))
    else:
        X_one = pd.DataFrame([row])[features]
        pred = pipe.predict(X_one)
        if target == "final_exam_score":
            st.success(f"Predicted final_exam_score: {float(pred):.2f}")
        else:
            st.success(f"Predicted pass_fail (0=Fail, 1=Pass): {int(pred)}")
