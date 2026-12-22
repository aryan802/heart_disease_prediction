import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Load trained objects
# --------------------------------

model = joblib.load("LR_heart_model.pkl")
scaler = joblib.load("heart_scaler.pkl")
expected_columns = joblib.load("heart_columns.pkl")


# --------------------------------
# 2. Page configuration
# --------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction")
st.markdown("Provide the following details to predict heart disease.")


# --------------------------------
# 3. User Inputs
# --------------------------------

age = st.slider("Age", 18, 100, 40)

sex = st.selectbox("Sex", ["M", "F"])

chest_pain = st.selectbox(
    "Chest Pain Type",
    ["ATA", "NAP", "TA", "ASY"]
)

resting_bp = st.number_input(
    "Resting Blood Pressure (mm Hg)",
    80, 200, 120
)

cholesterol = st.number_input(
    "Cholesterol (mg/dL)",
    100, 600, 200
)

fasting_bs = st.selectbox(
    "Fasting Blood Sugar > 120 mg/dL",
    [0, 1]
)

resting_ecg = st.selectbox(
    "Resting ECG",
    ["Normal", "ST", "LVH"]
)

max_hr = st.slider(
    "Maximum Heart Rate",
    60, 220, 150
)

exercise_angina = st.selectbox(
    "Exercise-Induced Angina",
    ["Y", "N"]
)

oldpeak = st.slider(
    "Oldpeak (ST Depression)",
    0.0, 6.0, 1.0
)

st_slope = st.selectbox(
    "ST Slope",
    ["Up", "Flat", "Down"]
)


# --------------------------------
# 4. Prediction
# --------------------------------

if st.button("Predict"):

    # Create input dictionary
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,

        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
        "ExerciseAngina_" + exercise_angina: 1,
        "ST_Slope_" + st_slope: 1
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([raw_input])

    # Add missing categorical columns
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Arrange columns in training order
    input_df = input_df[expected_columns]

    # --------------------------------
    # 5. Scale numerical features only
    # --------------------------------

    numerical_columns = scaler.feature_names_in_.tolist()

    scaled_values = scaler.transform(
        input_df[numerical_columns]
    )

    input_df[numerical_columns] = scaled_values

    # --------------------------------
    # 6. Verify model feature count
    # --------------------------------

    if input_df.shape[1] != model.n_features_in_:
        st.error(
            f"Feature mismatch! Model expects "
            f"{model.n_features_in_} features, "
            f"but received {input_df.shape[1]}."
        )


    else:

        # Generate prediction
        prediction = model.predict(input_df)[0]

        # Calculate probability
        probability = model.predict_proba(input_df)[0][1]

        # --------------------------------
        # 7. Display results
        # --------------------------------

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Heart Disease Probability",
            f"{probability:.2%}"
        )

        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")
