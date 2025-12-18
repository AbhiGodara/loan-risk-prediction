import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Loan Risk Advisor",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CONSTANTS
# =====================================================
XGB_PATH = "xgb_model.json"
GLOBAL_MEAN_TARGET = 0.798820
GITHUB_LINK = "https://github.com/AbhiGodara/loan-risk-prediction"

FINAL_FEATURES = [
    'annual_income',
    'debt_to_income_ratio',
    'credit_score',
    'loan_amount',
    'interest_rate',

    'grade_encoded',
    'education_encoded',
    'gender_encoded',
    'marital_encoded',

    'employment_status_Retired',
    'employment_status_Self-employed',
    'employment_status_Student',
    'employment_status_Unemployed',

    'loan_purpose_Car',
    'loan_purpose_Debt consolidation',
    'loan_purpose_Education',
    'loan_purpose_Home',
    'loan_purpose_Medical',
    'loan_purpose_Other',
    'loan_purpose_Vacation',

    'grade_letter_B',
    'grade_letter_C',
    'grade_letter_D',
    'grade_letter_E',
    'grade_letter_F',

    'loan_to_income',
    'monthly_debt'
]

# ---- Training statistics (example – replace if needed) ----
SCALER_STATS = {
    'annual_income': {'mean': 600000, 'std': 300000},
    'debt_to_income_ratio': {'mean': 0.35, 'std': 0.15},
    'credit_score': {'mean': 680, 'std': 60},
    'loan_amount': {'mean': 250000, 'std': 150000},
    'interest_rate': {'mean': 12.0, 'std': 4.0}
}

EDU_MAP = {
    "High School": 0,
    "Bachelor's": 1,
    "Master's": 2,
    "PhD": 3
}

GRADE_MAP = {
    'A1': 0, 'A2': 1, 'A3': 2, 'A4': 3, 'A5': 4,
    'B1': 5, 'B2': 6, 'B3': 7, 'B4': 8, 'B5': 9,
    'C1':10, 'C2':11, 'C3':12, 'C4':13, 'C5':14,
    'D1':15, 'D2':16, 'D3':17, 'D4':18, 'D5':19,
    'E1':20, 'E2':21, 'E3':22, 'E4':23, 'E5':24,
    'F1':25, 'F2':26, 'F3':27, 'F4':28, 'F5':29
}

# =====================================================
# HELPERS
# =====================================================
def scale(val, mean, std):
    return (val - mean) / std

@st.cache_resource
def load_model():
    booster = xgb.Booster()
    booster.load_model(XGB_PATH)
    return booster

def predict_and_explain(model, X):
    X = X.reindex(columns=FINAL_FEATURES, fill_value=0)

    # prob = model.predict_proba(X)[:, 1][0]
    dmat = xgb.DMatrix(X)
    prob = model.predict(dmat)[0]


    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1][0]
        base_val = explainer.expected_value[1]
    else:
        shap_vals = shap_values[0]
        base_val = explainer.expected_value

    return prob, shap_vals, base_val

# =====================================================
# MAIN APP
# =====================================================
def main():
    model = load_model()

    st.title("📊 Loan Risk Advisor")
    st.caption("Machine Learning–based loan repayment risk assessment")
    st.markdown("---")

    # ================= ABOUT SECTION =================
    with st.expander("ℹ️ About this application", expanded=True):
        st.write(
            """
            **Loan Risk Advisor** is a machine learning application that estimates the
            probability of a loan being repaid based on an applicant’s financial,
            demographic, and loan-related attributes.

            The model is trained using historical loan data and engineered features such as
            income-to-loan ratios, debt burden, and categorical encodings.
            
            **Key highlights:**
            - Uses an XGBoost classification model
            - Inputs are transformed to match training-time preprocessing
            - SHAP is used for transparent, feature-level explanations
            - Intended for educational and analytical purposes
            """
        )

    # ================= SIDEBAR INPUTS =================
    st.sidebar.header("Applicant Details")

    # --- Financial Inputs ---
    income = st.sidebar.number_input("Annual Income (₹)", 6000, 400000, 10000, 1000)
    loan_amount = st.sidebar.number_input("Loan Amount (₹)", 500, 50000, 20000, 500)
    credit_score = st.sidebar.slider("Credit Score", 300, 900, 680)
    interest_rate = st.sidebar.slider("Interest Rate (%)", 5.0, 30.0, 12.0, 0.1)
    dti = st.sidebar.slider("Debt-to-Income Ratio", 0.0, 1.0, 0.35, 0.01)

    # --- Categorical Inputs ---
    gender = st.sidebar.selectbox("Gender", ["Male", "Female", "Other"])
    marital = st.sidebar.selectbox("Marital Status", ["Single", "Married"])
    education = st.sidebar.selectbox("Education Level", list(EDU_MAP.keys()))
    employment = st.sidebar.selectbox(
        "Employment Status",
        ['Employed', 'Retired', 'Self-employed', 'Student', 'Unemployed']
    )
    purpose = st.sidebar.selectbox(
        "Loan Purpose",
        ['Car', 'Debt consolidation', 'Education', 'Home', 'Medical', 'Other', 'Vacation']
    )
    grade = st.sidebar.selectbox("Credit Grade (Subgrade)", list(GRADE_MAP.keys()))

    # ================= FEATURE BUILDING =================
    user_input = {}

    user_input['id'] = 0

    user_input['annual_income'] = scale(
        income, SCALER_STATS['annual_income']['mean'], SCALER_STATS['annual_income']['std']
    )
    user_input['loan_amount'] = scale(
        loan_amount, SCALER_STATS['loan_amount']['mean'], SCALER_STATS['loan_amount']['std']
    )
    user_input['credit_score'] = scale(
        credit_score, SCALER_STATS['credit_score']['mean'], SCALER_STATS['credit_score']['std']
    )
    user_input['interest_rate'] = scale(
        interest_rate, SCALER_STATS['interest_rate']['mean'], SCALER_STATS['interest_rate']['std']
    )
    user_input['debt_to_income_ratio'] = scale(
        dti, SCALER_STATS['debt_to_income_ratio']['mean'], SCALER_STATS['debt_to_income_ratio']['std']
    )

    user_input['gender_encoded'] = 1 if gender == "Female" else 0
    user_input['marital_encoded'] = 1 if marital == "Married" else 0
    user_input['education_encoded'] = EDU_MAP[education]
    user_input['grade_encoded'] = GRADE_MAP[grade]

    for s in ['Retired', 'Self-employed', 'Student', 'Unemployed']:
        user_input[f'employment_status_{s}'] = int(employment == s)

    for p in ['Car','Debt consolidation','Education','Home','Medical','Other','Vacation']:
        user_input[f'loan_purpose_{p}'] = int(purpose == p)

    for g in ['B','C','D','E','F']:
        user_input[f'grade_letter_{g}'] = int(grade.startswith(g))

    user_input['loan_to_income'] = loan_amount / (income + 1)
    user_input['monthly_debt'] = (income / 12) * dti

    input_df = pd.DataFrame([user_input])
    input_df = input_df.reindex(columns=FINAL_FEATURES, fill_value=0)

    # ================= PREDICTION =================
    prob, shap_vals, base_val = predict_and_explain(model, input_df)
    risk_pct = prob * 100

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Repayment Probability")
        st.metric(
            "Predicted Probability",
            f"{risk_pct:.2f}%",
            f"{(prob - GLOBAL_MEAN_TARGET) * 100:.2f} pts vs average"
        )

        if prob >= 0.85:
            st.success("🟢 Low Risk Applicant")
        elif prob >= 0.70:
            st.warning("🟡 Medium Risk Applicant")
        else:
            st.error("🔴 High Risk Applicant")

    with col2:
        st.subheader("Model Explanation (SHAP)")
        fig, ax = plt.subplots(figsize=(8, 10))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_vals,
                base_values=base_val,
                data=input_df.iloc[0],
                feature_names=FINAL_FEATURES
            ),
            show=False
        )
        st.pyplot(fig)

    st.header("Source Code & Deployment")
    st.markdown(f"The source code and the trained model are hosted publicly:")
    st.code(GITHUB_LINK)
    st.link_button("View on GitHub", "https://github.com/AbhiGodara/loan-risk-prediction", help="Opens the project repository in a new tab.")

# =====================================================
# RUN
# =====================================================
if __name__ == "__main__":
    main()
