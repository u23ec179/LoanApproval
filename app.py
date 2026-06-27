import pandas as pd
import joblib
import streamlit as st
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "2 loan_approval_data.csv"
MODEL_PATH = BASE_DIR / "loan_model.joblib"


@st.cache_resource
def load_assets():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    return df, model


def build_feature_frame(inputs: dict) -> pd.DataFrame:
    row = {
        "Applicant_Income": inputs["Applicant_Income"],
        "Coapplicant_Income": inputs["Coapplicant_Income"],
        "Employment_Status": inputs["Employment_Status"],
        "Age": inputs["Age"],
        "Marital_Status": inputs["Marital_Status"],
        "Dependents": inputs["Dependents"],
        "Credit_Score": inputs["Credit_Score"],
        "Existing_Loans": inputs["Existing_Loans"],
        "DTI_Ratio": inputs["DTI_Ratio"],
        "Savings": inputs["Savings"],
        "Collateral_Value": inputs["Collateral_Value"],
        "Loan_Amount": inputs["Loan_Amount"],
        "Loan_Term": inputs["Loan_Term"],
        "Loan_Purpose": inputs["Loan_Purpose"],
        "Property_Area": inputs["Property_Area"],
        "Education_Level": inputs["Education_Level"],
        "Gender": inputs["Gender"],
        "Employer_Category": inputs["Employer_Category"],
    }
    return pd.DataFrame([row])


def main():
    st.set_page_config(page_title="Loan Approval Assistant", page_icon="🏦", layout="centered")
    st.title("Loan Approval Predictor")
    st.write("Enter applicant details to estimate whether the loan is likely to be approved.")

    df, model = load_assets()

    with st.form("loan_form"):
        col1, col2 = st.columns(2)
        with col1:
            applicant_income = st.number_input("Applicant Income", min_value=0, value=50000)
            coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=10000)
            age = st.number_input("Age", min_value=18, max_value=80, value=30)
            credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
            dti_ratio = st.number_input("DTI Ratio", min_value=0.0, max_value=100.0, value=20.0, step=0.1)
            savings = st.number_input("Savings", min_value=0, value=10000)
            collateral_value = st.number_input("Collateral Value", min_value=0, value=50000)
            loan_amount = st.number_input("Loan Amount", min_value=0, value=100000)
            loan_term = st.number_input("Loan Term (months)", min_value=1, max_value=360, value=24)
        with col2:
            employment_status = st.selectbox("Employment Status", sorted(df["Employment_Status"].dropna().unique().tolist()))
            marital_status = st.selectbox("Marital Status", sorted(df["Marital_Status"].dropna().unique().tolist()))
            dependents = st.selectbox("Dependents", [0, 1, 2, 3])
            existing_loans = st.number_input("Existing Loans", min_value=0, max_value=10, value=1)
            loan_purpose = st.selectbox("Loan Purpose", sorted(df["Loan_Purpose"].dropna().unique().tolist()))
            property_area = st.selectbox("Property Area", sorted(df["Property_Area"].dropna().unique().tolist()))
            education_level = st.selectbox("Education Level", sorted(df["Education_Level"].dropna().unique().tolist()))
            gender = st.selectbox("Gender", sorted(df["Gender"].dropna().unique().tolist()))
            employer_category = st.selectbox("Employer Category", sorted(df["Employer_Category"].dropna().unique().tolist()))

        submitted = st.form_submit_button("Predict")

    if submitted:
        inputs = {
            "Applicant_Income": applicant_income,
            "Coapplicant_Income": coapplicant_income,
            "Employment_Status": employment_status,
            "Age": age,
            "Marital_Status": marital_status,
            "Dependents": dependents,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "DTI_Ratio": dti_ratio,
            "Savings": savings,
            "Collateral_Value": collateral_value,
            "Loan_Amount": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose,
            "Property_Area": property_area,
            "Education_Level": education_level,
            "Gender": gender,
            "Employer_Category": employer_category,
        }
        feature_frame = build_feature_frame(inputs)
        prediction = model.predict(feature_frame)[0]

        if prediction == 1:
            st.success("Prediction: Loan is likely to be approved")
        else:
            st.warning("Prediction: Loan is likely to be rejected")

        st.caption("Model uses the training pipeline from the notebook and returns a binary decision.")


if __name__ == "__main__":
    main()
