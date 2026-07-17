# 🏦 Loan Approval Prediction — Streamlit App

Predicts whether a loan application will be **approved or rejected**, trained
on a real dataset of 52,000 loan applications, with a full Streamlit interface
for live predictions, data exploration, and model performance comparison.

## Project structure
```
loan_approval_prediction/
├── requirements.txt
├── train_model.py         # trains & compares models, saves the best one
├── app.py                 # the Streamlit app
├── data/
│   └── loan_data.csv      # real dataset (52,000 rows, 27 columns)
└── model/
    ├── loan_model.pkl     # trained model (best of 3 candidates)
    ├── scaler.pkl         # fitted StandardScaler
    ├── encoders.pkl       # fitted LabelEncoders for categorical fields
    └── metadata.json      # metrics, feature list, feature importances
```

The `data/` and `model/` folders are already included and populated — you
don't have to retrain anything to run the app. Step 2 below is only needed
if you want to retrain (e.g. after installing on a machine with a different
scikit-learn version, or after editing the feature engineering).

## 1. Install requirements
```bash
pip install -r requirements.txt
```

## 2. (Optional) Retrain
```bash
python train_model.py
```
This is also the fix if you ever hit a `pickle`/`AttributeError` when loading
the model — it means your installed scikit-learn version doesn't match the
one the `.pkl` files were saved with, and retraining regenerates fresh files
that match your environment exactly.

## 3. Run the Streamlit app
```bash
streamlit run app.py
```
Then open the URL Streamlit prints (usually `http://localhost:8501`).

## What's inside the app
- **Predict tab** — full applicant form (personal, financial, loan details)
  → prediction with a probability gauge and plain-English key factors
- **Data Exploration tab** — approval rate by credit-score band and other
  features, income vs loan-amount scatter plot, raw data preview
- **Model Performance tab** — Logistic Regression / Random Forest / Gradient
  Boosting compared side by side, plus feature importance
- **About tab** — pipeline summary and key dataset findings

## Model details
Three models are trained and compared on a held-out test set (80/20 split,
stratified): Logistic Regression, Random Forest, and Gradient Boosting. The
one with the highest ROC-AUC is auto-selected. Current run selected
**Random Forest** (ROC-AUC ≈ 0.82, accuracy ≈ 85%) — see
`model/metadata.json` for exact numbers.

Features used: Gender, Age, Marital_Status, Dependents, Education,
Employment_Status, Occupation_Type, Residential_Status, City/Town,
Annual_Income, Monthly_Expenses, Credit_Score, Existing_Loans,
Total_Existing_Loan_Amount, Outstanding_Debt, Loan_History,
Loan_Amount_Requested, Loan_Term, Loan_Purpose, Interest_Rate, Loan_Type,
Co-Applicant, Bank_Account_History, Transaction_Frequency, Default_Risk,
plus engineered DTI (loan-to-income ratio), DebtBurdenRatio, and
NetAnnualIncome — all computed identically in training and at inference
time so the model learns a consistent, correctly-signed relationship.

### Key finding from this dataset
Approval is overwhelmingly driven by **Credit_Score**. There's a genuine gap
in the data between scores of ~630–684 (no applicants fall in that range);
below it, approval rates sit around 15%, above it they jump to ~85%, almost
regardless of other factors. Income and requested loan amount have a real
but secondary effect. Most demographic fields (gender, city, marital status)
have almost no measurable effect on approval in this dataset. This is a
property of the data itself, not a limitation of the pipeline — see the
Model Performance tab for the full feature-importance breakdown.

## Disclaimer
This project is for demonstration/learning purposes. It should not be used
for real lending decisions.
