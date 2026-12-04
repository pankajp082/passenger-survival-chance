import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def resolve_artifact(preferred_name):
    candidates = (
        preferred_name,
        preferred_name.replace(".pkl", " (1).pkl"),
    )
    for candidate in candidates:
        path = BASE_DIR / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {preferred_name}. "
        f"Place it in {BASE_DIR} or use the available numbered copy."
    )


@st.cache_resource
def load_artifacts():
    model = joblib.load(resolve_artifact("Logistic_titanic.pkl"))
    scaler = joblib.load(resolve_artifact("scaler.pkl"))
    expected_columns = joblib.load(resolve_artifact("columns.pkl"))
    return model, scaler, list(expected_columns)


model, scaler, expected_columns = load_artifacts()

st.set_page_config(page_title="Titanic Survival Prediction", page_icon=":material/directions_boat:")
st.title("Titanic Survival Prediction")
st.markdown("Enter the passenger details below to estimate Titanic survival probability.")

pclass = st.selectbox("Passenger Class (Pclass)", [1, 2, 3], index=2)
sex = st.selectbox("Sex", ["Male", "Female"])
title = st.selectbox("Title", ["Mr.", "Miss.", "Mrs.", "Master.", "Other"])
age = st.slider("Age", 0.0, 80.0, 28.0, 0.5)
sibsp = st.number_input("Siblings / Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children Aboard (Parch)", min_value=0, max_value=10, value=0)
fare = st.number_input("Ticket Fare (£)", min_value=0.0, max_value=600.0, value=14.45, step=0.5)
embarked = st.selectbox(
    "Port of Embarkation",
    ["S", "C", "Q"],
    format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x],
)
deck = st.selectbox(
    "Cabin Deck",
    ["M", "A", "B", "C", "D", "E", "F", "G", "T"],
    format_func=lambda x: "Missing / Unknown (M)" if x == "M" else f"Deck {x}",
)

if st.button("Predict"):
    # Compute the same engineered features used during training
    family_size = sibsp + parch + 1
    individual_fare = fare / family_size

    if family_size == 1:
        family_type = "alone"
    elif 1 < family_size < 5:
        family_type = "small"
    else:
        family_type = "large"

    sex_code = "male" if sex == "Male" else "female"

    raw_input = {
        "Pclass": pclass,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "individual_fare": individual_fare,
        "family_size": family_size,
        f"Sex_{sex_code}": 1,
        f"Embarked_{embarked}": 1,
        f"family_type_{family_type}": 1,
        f"title_{title}": 1,
        f"deck_{deck}": 1,
    }

    input_df = pd.DataFrame([raw_input])

    # Align with exact training columns (fills dropped reference categories with 0)
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    numeric_columns = list(getattr(scaler, "feature_names_in_", [
        "Age",
        "Fare",
        "individual_fare",
        "SibSp",
        "Parch",
        "family_size",
    ]))
    input_df[numeric_columns] = scaler.transform(input_df[numeric_columns])
    model_input = input_df.to_numpy()
    prediction = model.predict(model_input)[0]

    if prediction == 1:
        st.success("Passenger is likely to SURVIVE")
    else:
        st.error("Passenger is likely NOT to survive")

    if hasattr(model, "predict_proba"):
        survival_probability = model.predict_proba(model_input)[0]
        survived_class_index = list(model.classes_).index(1)
        st.progress(
            float(survival_probability[survived_class_index]),
            text=f"Estimated survival probability: {survival_probability[survived_class_index]:.1%}",
        )