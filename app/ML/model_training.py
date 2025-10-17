import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import accuracy_score

df = pd.read_csv("app/data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
df['TotalCharges'] = df['TotalCharges'].astype(float)
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].mean())

df = df.drop('customerID', axis = 1)
df['Churn'] = df['Churn'].map({'Yes' : 1, 'No' : 0})

cat_cols = df.select_dtypes(include=['object']).columns
num_cols = df.select_dtypes(include=['int64', 'float64']).columns

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

X = df.drop('Churn', axis = 1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
print(X_train.shape)
X_test = scaler.transform(X_test)
print(X_test.shape)

# best_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
# best_model.fit(X_train, y_train)

# joblib.dump(best_model, 'app/ML/churn_model.pkl')
joblib.dump(scaler, 'app/ML/scaler.pkl')
print("Scaler saved")