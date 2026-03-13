import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Load cleaned data
df = pd.read_csv('loancleaned.csv')

# Features and target
feature_cols = [
    'Unnamed: 0', 'Gender', 'Married', 'Dependents', 'Education', 'Self_Employed',
    'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History',
    'TotalIncome', 'EMI_Income_Ratio', 'Log_ApplicantIncome', 'Log_CoapplicantIncome',
    'Log_LoanAmount', 'Log_TotalIncome', 'Has_Coapplicant', 'HighLoan',
    'Area_Rural', 'Area_Semiurban', 'Area_Urban'
]
X = df[feature_cols]
y = df['Loan_Status']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Simple LogisticRegression without scaler (app handles scaler=None)
model = LogisticRegression(random_state=42, max_iter=1000)
scaler = None

# Fit
model.fit(X_train, y_train)

# Save
joblib.dump(model, 'modele_logistic_regression.pkl')
if scaler:
    joblib.dump(scaler, 'models/scaler.pkl')

# Verify
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print('Model trained successfully!')
print(f'Train accuracy: {train_score:.3f}')
print(f'Test accuracy: {test_score:.3f}')
print('Features:', model.feature_names_in_)

