# Loan Approval Streamlit App 🏦

## Overview
Streamlit app for predicting loan approval using logistic regression model trained on cleaned loan dataset.
Features:
- Data exploration with interactive plots (histograms, boxplots, correlation heatmap)
- Real-time predictions with feature importance explanations
- Model performance metrics (accuracy, ROC, confusion matrix)

## Files
- `app.py`: Main Streamlit app
- `loanapproval.csv`: Raw dataset
- `loancleaned.csv`: Processed features (22 engineered features)
- `modele_logistic_regression.pkl`: Trained LogisticRegression model (test acc ~85%)
- `data_preprocessing.py`: Data cleaning & feature engineering
- `train_model.py`: Model training script

## Setup & Run
1. `pip install -r requirements.txt`
2. `streamlit run app.py`

## Model Features (order exact)
Unnamed: 0, Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, TotalIncome, EMI_Income_Ratio, Log_ApplicantIncome, Log_CoapplicantIncome, Log_LoanAmount, Log_TotalIncome, Has_Coapplicant, HighLoan, Area_Rural, Area_Semiurban, Area_Urban

## Tech Stack
- Streamlit
- Plotly
- Scikit-learn (LogisticRegression)
- Pandas, NumPy, Joblib

Built with BLACKBOXAI assistance.
