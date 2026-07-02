import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="Employee Salary Prediction",
    page_icon="💼",
    layout="centered"
)

st.title("💼 Employee Salary Prediction")
st.write("### Lasso Regression Model")

st.divider()

# -----------------------------------
# Load Dataset
# -----------------------------------

df = pd.read_csv("employee_salary_lasso.csv")

# Features and Target
X = df.drop(columns=["salary"])
y = df["salary"]

# -----------------------------------
# Train-Test Split
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Feature Scaling
# -----------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------
# Train Lasso Model
# -----------------------------------

model = Lasso(alpha=0.1)

model.fit(X_train_scaled, y_train)

st.success("✅ Model Trained Successfully")

st.divider()

# -----------------------------------
# User Inputs
# -----------------------------------

st.subheader("Employee Details")

employee_id = st.number_input(
    "Employee ID",
    min_value=1,
    value=16
)

experience = st.slider(
    "Experience (Years)",
    0,
    30,
    5
)

education_level = st.slider(
    "Education Level",
    10,
    20,
    15
)

skill_rating = st.slider(
    "Skill Rating",
    0,
    100,
    75
)

projects_completed = st.slider(
    "Projects Completed",
    0,
    30,
    8
)

certifications = st.slider(
    "Certifications",
    0,
    15,
    3
)

working_hours = st.slider(
    "Working Hours Per Week",
    30,
    60,
    45
)

performance_score = st.slider(
    "Performance Score",
    0,
    100,
    80
)

department_score = st.slider(
    "Department Score",
    0,
    100,
    80
)

communication_score = st.slider(
    "Communication Score",
    0,
    100,
    80
)

st.divider()

# -----------------------------------
# Prediction
# -----------------------------------

if st.button("Predict Salary"):

    input_df = pd.DataFrame({

        "employee_id":[employee_id],
        "experience":[experience],
        "education_level":[education_level],
        "skill_rating":[skill_rating],
        "projects_completed":[projects_completed],
        "certifications":[certifications],
        "working_hours_per_week":[working_hours],
        "performance_score":[performance_score],
        "department_score":[department_score],
        "communication_score":[communication_score]

    })

    input_scaled = scaler.transform(input_df)

    salary = model.predict(input_scaled)[0]

    salary = max(20000, salary)

    st.success(f"## 💰 Predicted Salary")

    st.metric(
        label="Annual Salary",
        value=f"₹ {salary:,.0f}"
    )

    st.divider()

    if salary >= 100000:

        st.success("⭐ Excellent Employee")

    elif salary >= 80000:

        st.success("😊 High Performer")

    elif salary >= 60000:

        st.info("👍 Good Performer")

    elif salary >= 40000:

        st.warning("🙂 Average Performer")

    else:

        st.error("⚠ Needs Improvement")

    st.subheader("📋 Suggestions")

    if experience < 5:
        st.write("✔ Gain more industry experience.")

    if skill_rating < 80:
        st.write("✔ Improve technical skills.")

    if certifications < 5:
        st.write("✔ Earn additional certifications.")

    if projects_completed < 8:
        st.write("✔ Participate in more projects.")

    if communication_score < 80:
        st.write("✔ Improve communication skills.")

st.divider()

if st.checkbox("Show Dataset"):
    st.dataframe(df)

if st.checkbox("Dataset Statistics"):
    st.write(df.describe())