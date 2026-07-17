"""
app.py
Streamlit app for Loan Approval Prediction — trained on the real
Loan Dataset (52,000 applications).
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Loan Approval Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_artifacts():
    model = joblib.load("model/loan_model.pkl")
    scaler = joblib.load("model/scaler.pkl")
    encoders = joblib.load("model/encoders.pkl")
    with open("model/metadata.json") as f:
        metadata = json.load(f)
    return model, scaler, encoders, metadata


@st.cache_data
def load_data():
    return pd.read_csv("data/loan_data.csv")


model, scaler, encoders, metadata = load_artifacts()
df_raw = load_data()
feature_cols = metadata["feature_cols"]

CATEGORICAL_COLS = [
    "Gender", "Marital_Status", "Education", "Employment_Status",
    "Occupation_Type", "Residential_Status", "City/Town",
    "Loan_Purpose", "Loan_Type", "Co-Applicant",
]

st.title("🏦 Loan Approval Prediction")
st.caption(f"Model in use: **{metadata['best_model']}**  |  "
           f"Test ROC-AUC: **{metadata['metrics'][metadata['best_model']]['roc_auc']:.3f}**  |  "
           f"Trained on **{len(df_raw):,}** real applications")

tab_predict, tab_explore, tab_performance, tab_about = st.tabs(
    ["🔮 Predict", "📊 Data Exploration", "📈 Model Performance", "ℹ️ About"]
)

# ============================================================
# TAB 1 — PREDICTION
# ============================================================
with tab_predict:
    st.subheader("Enter applicant details")

    st.markdown("##### Personal")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gender = st.selectbox("Gender", sorted(df_raw["Gender"].unique()))
    with c2:
        age = st.number_input("Age", min_value=18, max_value=90, value=32)
    with c3:
        marital_status = st.selectbox("Marital Status", sorted(df_raw["Marital_Status"].unique()))
    with c4:
        dependents = st.number_input("Dependents", min_value=0, max_value=10, value=0)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        education = st.selectbox("Education", sorted(df_raw["Education"].unique()))
    with c6:
        employment_status = st.selectbox("Employment Status", sorted(df_raw["Employment_Status"].unique()))
    with c7:
        occupation_type = st.selectbox("Occupation Type", sorted(df_raw["Occupation_Type"].unique()))
    with c8:
        residential_status = st.selectbox("Residential Status", sorted(df_raw["Residential_Status"].unique()))

    city = st.selectbox("City / Town", sorted(df_raw["City/Town"].unique()))

    st.markdown("##### Financial profile")
    c9, c10, c11, c12 = st.columns(4)
    with c9:
        annual_income = st.number_input("Annual Income ($)", min_value=0, value=60000, step=1000)
    with c10:
        monthly_expenses = st.number_input("Monthly Expenses ($)", min_value=0, value=2500, step=100)
    with c11:
        credit_score = st.slider("Credit Score", min_value=300, max_value=849, value=700)
    with c12:
        existing_loans = st.number_input("Existing Loans (count)", min_value=0, max_value=10, value=0)

    c13, c14, c15, c16 = st.columns(4)
    with c13:
        total_existing_loan_amt = st.number_input("Total Existing Loan Amount ($)", min_value=0, value=10000, step=500)
    with c14:
        outstanding_debt = st.number_input("Outstanding Debt ($)", min_value=0, value=10000, step=500)
    with c15:
        loan_history = st.selectbox("Loan History (prior defaults?)", ["No prior default (1)", "Prior default (0)"])
    with c16:
        default_risk = st.slider("Default Risk Score (0-1)", min_value=0.0, max_value=1.0, value=0.3, step=0.01)

    c17, c18 = st.columns(2)
    with c17:
        bank_account_history = st.number_input("Bank Account History (years)", min_value=0, max_value=40, value=5)
    with c18:
        transaction_frequency = st.number_input("Transaction Frequency (per month)", min_value=0, max_value=100, value=15)

    st.markdown("##### Loan details")
    c19, c20, c21, c22 = st.columns(4)
    with c19:
        loan_amount = st.number_input("Loan Amount Requested ($)", min_value=100, value=20000, step=500)
    with c20:
        loan_term = st.number_input("Loan Term (months)", min_value=1, max_value=480, value=180)
    with c21:
        loan_purpose = st.selectbox("Loan Purpose", sorted(df_raw["Loan_Purpose"].unique()))
    with c22:
        loan_type = st.selectbox("Loan Type", sorted(df_raw["Loan_Type"].unique()))

    c23, _ = st.columns(2)
    with c23:
        interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=40.0, value=10.0, step=0.1)
    co_applicant = st.selectbox("Co-Applicant", sorted(df_raw["Co-Applicant"].unique()))

    st.markdown("---")
    predict_btn = st.button("🔍 Check Loan Eligibility", type="primary", use_container_width=True)

    if predict_btn:
        loan_history_val = 1 if loan_history.startswith("No prior") else 0

        dti = loan_amount / (annual_income + 1)
        debt_burden_ratio = (outstanding_debt + total_existing_loan_amt) / (annual_income + 1)
        net_annual_income = annual_income - (monthly_expenses * 12)

        input_dict = {
            "Gender": gender,
            "Age": age,
            "Marital_Status": marital_status,
            "Dependents": dependents,
            "Education": education,
            "Employment_Status": employment_status,
            "Occupation_Type": occupation_type,
            "Residential_Status": residential_status,
            "City/Town": city,
            "Annual_Income": annual_income,
            "Monthly_Expenses": monthly_expenses,
            "Credit_Score": credit_score,
            "Existing_Loans": existing_loans,
            "Total_Existing_Loan_Amount": total_existing_loan_amt,
            "Outstanding_Debt": outstanding_debt,
            "Loan_History": loan_history_val,
            "Loan_Amount_Requested": loan_amount,
            "Loan_Term": loan_term,
            "Loan_Purpose": loan_purpose,
            "Interest_Rate": interest_rate,
            "Loan_Type": loan_type,
            "Co-Applicant": co_applicant,
            "Bank_Account_History": bank_account_history,
            "Transaction_Frequency": transaction_frequency,
            "Default_Risk": default_risk,
            "DTI": dti,
            "DebtBurdenRatio": debt_burden_ratio,
            "NetAnnualIncome": net_annual_income,
        }
        input_df = pd.DataFrame([input_dict])

        for col in CATEGORICAL_COLS:
            le = encoders[col]
            val = str(input_df.at[0, col])
            if val not in le.classes_:
                val = le.classes_[0]
            input_df[col] = le.transform([val])

        input_df = input_df[feature_cols]
        input_scaled = scaler.transform(input_df)

        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0][1]

        result_col, gauge_col = st.columns([1, 1])

        with result_col:
            if pred == 1:
                st.success("✅ Loan Likely APPROVED")
            else:
                st.error("❌ Loan Likely REJECTED")
            st.metric("Approval Probability", f"{proba*100:.1f}%")

            st.markdown("#### Key factors")
            factors = []
            if credit_score >= 685:
                factors.append("✅ Credit score is in the strong-approval range (685+) — the single biggest positive factor here.")
            elif credit_score <= 629:
                factors.append("⚠️ Credit score is in the weak-approval range (≤629) — the single biggest risk factor here.")
            else:
                factors.append("ℹ️ Credit score sits in an unusual middle zone rarely seen in the training data — treat this prediction with extra caution.")
            if dti > 0.5:
                factors.append("⚠️ Loan amount is very high relative to annual income.")
            elif dti < 0.15:
                factors.append("✅ Loan amount is modest relative to annual income.")
            if annual_income < 30000:
                factors.append("⚠️ Annual income is on the lower end of applicants in this dataset.")
            if loan_history_val == 0:
                factors.append("⚠️ Prior loan default on record.")
            for f in factors:
                st.write(f)

        with gauge_col:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=proba * 100,
                title={"text": "Approval Probability (%)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#2E86AB"},
                    "steps": [
                        {"range": [0, 40], "color": "#f8d7da"},
                        {"range": [40, 70], "color": "#fff3cd"},
                        {"range": [70, 100], "color": "#d4edda"},
                    ],
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                },
            ))
            fig.update_layout(height=300, margin=dict(t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

# ============================================================
# TAB 2 — DATA EXPLORATION
# ============================================================
with tab_explore:
    st.subheader("Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Applications", f"{len(df_raw):,}")
    c2.metric("Approval Rate", f"{df_raw['Loan_Approval_Status'].mean()*100:.1f}%")
    c3.metric("Avg Annual Income", f"${df_raw['Annual_Income'].mean():,.0f}")
    c4.metric("Avg Credit Score", f"{df_raw['Credit_Score'].mean():.0f}")

    st.markdown("#### Approval rate by Credit Score band")
    bins = pd.cut(df_raw["Credit_Score"], bins=[300, 450, 550, 630, 684, 740, 800, 850])
    rate = df_raw.groupby(bins, observed=True)["Loan_Approval_Status"].mean().reset_index()
    rate["Credit_Score"] = rate["Credit_Score"].astype(str)
    fig = px.bar(rate, x="Credit_Score", y="Loan_Approval_Status",
                 labels={"Loan_Approval_Status": "Approval Rate"},
                 color="Loan_Approval_Status", color_continuous_scale="Blues")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Approval rate by other features")
    feature_pick = st.selectbox(
        "Choose a feature",
        ["Education", "Employment_Status", "Occupation_Type", "Marital_Status",
         "Residential_Status", "City/Town", "Loan_Purpose", "Loan_Type"]
    )
    rate_df = (
        df_raw.groupby(feature_pick)["Loan_Approval_Status"]
        .mean().mul(100).reset_index(name="Approval Rate (%)")
    )
    fig2 = px.bar(rate_df, x=feature_pick, y="Approval Rate (%)",
                  color="Approval Rate (%)", color_continuous_scale="Blues")
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Income vs Loan Amount Requested")
    sample = df_raw.sample(min(3000, len(df_raw)), random_state=1)
    fig3 = px.scatter(
        sample, x="Annual_Income", y="Loan_Amount_Requested",
        color=sample["Loan_Approval_Status"].map({1: "Approved", 0: "Rejected"}),
        color_discrete_map={"Approved": "#2ecc71", "Rejected": "#e74c3c"},
        opacity=0.5, hover_data=["Credit_Score"]
    )
    st.plotly_chart(fig3, use_container_width=True)

    with st.expander("View raw data sample"):
        st.dataframe(df_raw.head(50), use_container_width=True)

# ============================================================
# TAB 3 — MODEL PERFORMANCE
# ============================================================
with tab_performance:
    st.subheader("Model Comparison")
    metrics_df = pd.DataFrame(metadata["metrics"]).T
    st.dataframe(metrics_df.style.highlight_max(axis=0, color="lightgreen"), use_container_width=True)

    st.markdown("#### Feature Importance")
    imp = pd.Series(metadata["feature_importance"]).sort_values(ascending=True)
    fig4 = px.bar(imp, orientation="h", labels={"value": "Importance", "index": "Feature"})
    st.plotly_chart(fig4, use_container_width=True)
    st.caption(
        "Credit_Score, Loan_Amount_Requested, and Annual_Income dominate. Most demographic "
        "fields (gender, city, marital status, etc.) contribute almost nothing — this is a "
        "property of the underlying data, not a limitation of the model."
    )

# ============================================================
# TAB 4 — ABOUT
# ============================================================
with tab_about:
    st.markdown("""
    ### About this app
    This app predicts whether a loan application is likely to be **approved or rejected**,
    trained on a real dataset of 52,000 loan applications.

    **Pipeline:**
    1. `data/loan_data.csv` — the real loan applications dataset
    2. `train_model.py` — cleans data, engineers features (debt-to-income ratio,
       debt burden ratio, net annual income), trains & compares Logistic Regression /
       Random Forest / Gradient Boosting, saves the best model
    3. `app.py` — this Streamlit interface for live predictions

    **Key finding from this dataset:** approval is overwhelmingly driven by **Credit_Score**.
    There's a real gap in the data between scores of ~630-684; below that range approval
    rates are ~15%, above it they jump to ~85%, almost regardless of other factors. Income
    and requested loan amount have a secondary effect; most other fields (gender, city,
    marital status) have almost no measurable effect on approval in this dataset.

    **Disclaimer:** This is a demo project. It should not be used for real lending decisions.
    """)
