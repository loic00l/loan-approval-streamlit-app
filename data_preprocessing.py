import pandas as pd
import numpy as np

# Load raw data
df = pd.read_csv('loanapproval.csv')

# Drop Loan_ID
df = df.drop('Loan_ID', axis=1)

# Handle missing values
df['LoanAmount'].fillna(df['LoanAmount'].median(), inplace=True)
df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median(), inplace=True)
df['Credit_History'].fillna(1.0, inplace=True)  # Assume good if missing
df['Dependents'].fillna('0', inplace=True)

# Encode categoricals matching app logic - fillna first
df['Gender'].fillna('Male', inplace=True)
df['Married'].fillna('No', inplace=True)
df['Education'].fillna('Graduate', inplace=True)
df['Self_Employed'].fillna('No', inplace=True)
df['Credit_History'].fillna(1.0, inplace=True)
df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})
df['Married'] = df['Married'].map({'Yes': 1, 'No': 0})
df['Education'] = df['Education'].map({'Graduate': 1, 'Not Graduate': 0})
df['Self_Employed'] = df['Self_Employed'].map({'Yes': 1, 'No': 0})
df['Loan_Status'] = df['Loan_Status'].map({'Y': 1, 'N': 0})

# Dependents: '3+' -> 3
df['Dependents'] = df['Dependents'].replace('3+', 3).astype(int)

# Property_Area one-hot
area_dummies = pd.get_dummies(df['Property_Area'], prefix='Area')
df = pd.concat([df.drop('Property_Area', axis=1), area_dummies], axis=1)

# Feature engineering matching app prediction code exactly
df['TotalIncome'] = np.maximum(df['ApplicantIncome'] + df['CoapplicantIncome'], 1)
df['EMI'] = df['LoanAmount'] * 1000 / df['Loan_Amount_Term']
df['EMI_Income_Ratio'] = df['EMI'] / df['TotalIncome']
df['Log_TotalIncome'] = np.log(df['TotalIncome'])
df['Log_ApplicantIncome'] = np.log(df['ApplicantIncome'] + 1)
df['Log_CoapplicantIncome'] = np.log(df['CoapplicantIncome'] + 1)
df['Log_LoanAmount'] = np.log(df['LoanAmount'] + 1)
df['Log_TotalIncome'] = np.log(df['TotalIncome'] + 1)
df['Has_Coapplicant'] = (df['CoapplicantIncome'] > 0).astype(int)
df['HighLoan'] = (df['LoanAmount'] > 128).astype(int)

# Reorder columns to match model's expected order from app.py input_data
feature_order = [
    'Unnamed: 0', 'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
    'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
    'TotalIncome', 'EMI_Income_Ratio', 'Log_ApplicantIncome', 'Log_CoapplicantIncome',
    'Log_LoanAmount', 'Log_TotalIncome', 'Has_Coapplicant', 'HighLoan',
    'Area_Rural', 'Area_Semiurban', 'Area_Urban'
]

# Add Unnamed: 0 as index
df.insert(0, 'Unnamed: 0', range(len(df)))

# Select and reorder
df_clean = df[feature_order + ['Loan_Status']]  # + target

# Save
df_clean.to_csv('loancleaned.csv')
print('loancleaned.csv created successfully!')
print(df_clean.head())
print(df_clean.columns.tolist())

