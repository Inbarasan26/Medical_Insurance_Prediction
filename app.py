import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Page configuration
st.set_page_config(
    page_title="Medical Insurance Prediction",
    page_icon="🏥",
    layout="centered"
)

# Load dataset
data = pd.read_csv("insurance.csv")

# Encode categorical values
data["sex"] = data["sex"].map({
    "male": 1,
    "female": 0
})

data["smoker"] = data["smoker"].map({
    "yes": 1,
    "no": 0
})

data = pd.get_dummies(data, columns=["region"], dtype=int)

# Input and target
X = data.drop("charges", axis=1)
y = data["charges"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest model
rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

# Model accuracy
rf_pred = rf_model.predict(X_test)
r2 = r2_score(y_test, rf_pred)

# Title
st.title("🏥 Medical Insurance Cost Prediction")

st.write(
    "Enter the person's details below to estimate "
    "the medical insurance cost."
)

st.divider()

# User inputs
st.subheader("👤 Personal Details")

age = st.number_input(
    "Age",
    min_value=1,
    max_value=100,
    value=25
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

st.subheader("⚖️ Body Details")

weight = st.number_input(
    "Weight (kg)",
    min_value=1.0,
    max_value=300.0,
    value=70.0
)

height = st.number_input(
    "Height (cm)",
    min_value=50.0,
    max_value=250.0,
    value=175.0
)

children = st.number_input(
    "Number of Children",
    min_value=0,
    max_value=10,
    value=0
)

st.subheader("🏠 Other Details")

smoker = st.selectbox(
    "Are you a smoker?",
    ["No", "Yes"]
)

region = st.selectbox(
    "Region",
    [
        "Northeast",
        "Northwest",
        "Southeast",
        "Southwest"
    ]
)

st.divider()

# Prediction
if st.button(
    "🔍 Predict Insurance Cost",
    use_container_width=True
):

    # Calculate BMI
    height_m = height / 100
    bmi = weight / (height_m ** 2)

    # Convert values
    sex_value = 1 if sex == "Male" else 0
    smoker_value = 1 if smoker == "Yes" else 0

    # User data
    user_data = pd.DataFrame({
        "age": [age],
        "sex": [sex_value],
        "bmi": [bmi],
        "children": [children],
        "smoker": [smoker_value],
        "region_northeast": [
            1 if region == "Northeast" else 0
        ],
        "region_northwest": [
            1 if region == "Northwest" else 0
        ],
        "region_southeast": [
            1 if region == "Southeast" else 0
        ],
        "region_southwest": [
            1 if region == "Southwest" else 0
        ]
    })

    # Prediction
    prediction = rf_model.predict(user_data)

    # Convert predicted amount to Indian Rupees
    usd_to_inr = 85
    prediction_inr = prediction[0] * usd_to_inr
    st.success("Prediction Completed Successfully! 🎉")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Calculated BMI",
            f"{bmi:.2f}"
        )

    with col2:
        st.metric(
            "Estimated Insurance Cost",
            f"₹ {prediction_inr:,.2f}"
        )

    st.divider()

    st.info(
        f"🤖 Model R² Score: {r2 * 100:.2f}%"
    )

st.caption(
    "Medical Insurance Cost Prediction using Machine Learning"
)
st.divider()

st.subheader("📌 About This Project")

st.write(
    """
    Medical Insurance Cost Prediction is a Machine Learning project
    that predicts the estimated medical insurance cost based on
    personal and health-related information.
    """
)

st.subheader("🤖 Machine Learning Model")

st.write(
    """
    This project uses the Random Forest Regression algorithm
    to predict medical insurance costs.
    """
)

st.info(f"📊 Model R² Score: {r2 * 100:.2f}%")

st.subheader("⚙️ How It Works")

st.write(
    """
    1. User enters personal details.
    2. Weight and height are used to calculate BMI automatically.
    3. Categorical data is converted into numerical values.
    4. The trained Random Forest model processes the input.
    5. The system predicts the estimated insurance cost.
    """
)

st.subheader("📋 Input Features")

st.write(
    """
    • Age  
    • Sex  
    • Weight  
    • Height  
    • BMI  
    • Number of Children  
    • Smoking Status  
    • Region
    """
)

st.caption(
    "Medical Insurance Cost Prediction using Machine Learning"
)