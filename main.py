
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/train.csv")

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)
print(df.head())

# Remove Loan_ID
df.drop("Loan_ID", axis=1, inplace=True)

# Separate numeric and categorical columns
numeric_cols = df.select_dtypes(include=np.number).columns
categorical_cols = df.select_dtypes(exclude=np.number).columns

# Fill missing numeric values with median
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with mode
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Display results
print("\nMissing Values:")
print(df.isnull().sum())

print("\nPreprocessing Completed!")
print("Final Shape:", df.shape)
print("\nDataset Preview:")
print(df.head())

# FEATURE ENGINEERING

# Income features
df['total_income'] = df['ApplicantIncome'] + df['CoapplicantIncome']
df['income_diff'] = abs(df['ApplicantIncome'] - df['CoapplicantIncome'])
df['income_ratio'] = df['ApplicantIncome'] / (df['CoapplicantIncome'] + 1)
df['income_log'] = np.log1p(df['ApplicantIncome'])
df['total_income_log'] = np.log1p(df['total_income'])

# Loan features
df['loan_log'] = np.log1p(df['LoanAmount'])
df['loan_sqrt'] = np.sqrt(df['LoanAmount'])
df['loan_to_income_ratio'] = df['LoanAmount'] / (df['total_income'] + 1)
df['loan_to_total_income'] = df['LoanAmount'] / (df['total_income'] + 1)
df['loan_per_person'] = df['LoanAmount'] / (df['Dependents'].replace('3+', '3').astype(float) + 1)

# Credit features
df['credit_with_income'] = df['Credit_History'] * df['total_income']
df['credit_with_loan'] = df['Credit_History'] * df['LoanAmount']

# Applicant features
df['has_dependents'] = (df['Dependents'] != '0').astype(int)
df['is_married'] = (df['Married'] == 'Yes').astype(int)
df['is_graduate'] = (df['Education'] == 'Graduate').astype(int)
df['self_employed_flag'] = (df['Self_Employed'] == 'Yes').astype(int)

# Additional interaction features
df['income_loan_product'] = df['ApplicantIncome'] * df['LoanAmount']
df['applicant_income_squared'] = df['ApplicantIncome'] ** 2
df['coapplicant_income_squared'] = df['CoapplicantIncome'] ** 2
df['loan_term_log'] = np.log1p(df['Loan_Amount_Term'])
df['income_per_dependent'] = df['total_income'] / (df['Dependents'].replace('3+', '3').astype(float) + 1)
df['property_rural'] = (df['Property_Area'] == 'Rural').astype(int)
df['property_urban'] = (df['Property_Area'] == 'Urban').astype(int)
df['property_semiurban'] = (df['Property_Area'] == 'Semiurban').astype(int)

print("\nFeature Engineering Completed!")
print("Total Features:", df.shape[1] - 1)
print(df.head())

# DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Loan Status Distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Status Distribution")
plt.savefig("loan_status.png")
plt.show()

# 2. Applicant Income
plt.figure(figsize=(6,4))
sns.histplot(df['ApplicantIncome'], kde=True)
plt.title("Applicant Income Distribution")
plt.savefig("income.png")
plt.show()

# 3. Loan Amount
plt.figure(figsize=(6,4))
sns.histplot(df['LoanAmount'], kde=True)
plt.title("Loan Amount Distribution")
plt.savefig("loan_amount.png")
plt.show()

# 4. Credit History
plt.figure(figsize=(6,4))
sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
plt.title("Credit History Analysis")
plt.savefig("credit_history.png")
plt.show()

# 5. Correlation Heatmap
numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("correlation.png")
plt.show()

print("EDA Visualization Completed!")

# DATA VISUALIZATION

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(6,4))
sns.countplot(x='Loan_Status', data=df)
plt.title("Loan Status Distribution")
plt.savefig("loan_status.png")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['ApplicantIncome'], kde=True)
plt.title("Applicant Income")
plt.savefig("income.png")
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['LoanAmount'], kde=True)
plt.title("Loan Amount")
plt.savefig("loan_amount.png")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Credit_History', hue='Loan_Status', data=df)
plt.title("Credit History")
plt.savefig("credit_history.png")
plt.show()

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(12,8))
sns.heatmap(numeric_df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.savefig("correlation.png")
plt.show()

print("EDA Completed Successfully!")

# MODEL TRAINING

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE

# Encode categorical columns
data = df.copy()

for col in data.select_dtypes(include='object').columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Split features and target
X = data.drop('Loan_Status', axis=1)
y = data['Loan_Status']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply SMOTE
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=12,
    class_weight='balanced',
    random_state=42
)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

print("\nRandom Forest Accuracy:",
      accuracy_score(y_test, rf_pred))

print(classification_report(y_test, rf_pred))

# Gradient Boosting
gb = GradientBoostingClassifier(
    n_estimators=150,
    learning_rate=0.1,
    max_depth=6,
    random_state=42
)

gb.fit(X_train, y_train)

gb_pred = gb.predict(X_test)

print("\nGradient Boosting Accuracy:",
      accuracy_score(y_test, gb_pred))

print(classification_report(y_test, gb_pred))

# MODEL EVALUATION

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

import matplotlib.pyplot as plt

# Random Forest Confusion Matrix
cm = confusion_matrix(y_test, rf_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm
).plot()

plt.title("Random Forest Confusion Matrix")
plt.savefig("rf_confusion_matrix.png")
plt.show()

# Gradient Boosting Confusion Matrix
cm2 = confusion_matrix(y_test, gb_pred)

ConfusionMatrixDisplay(
    confusion_matrix=cm2
).plot()

plt.title("Gradient Boosting Confusion Matrix")
plt.savefig("gb_confusion_matrix.png")
plt.show()

# ROC Curve
rf_prob = rf.predict_proba(X_test)[:, 1]
gb_prob = gb.predict_proba(X_test)[:, 1]

rf_auc = roc_auc_score(y_test, rf_prob)
gb_auc = roc_auc_score(y_test, gb_prob)

rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)
gb_fpr, gb_tpr, _ = roc_curve(y_test, gb_prob)

plt.figure(figsize=(7,5))

plt.plot(rf_fpr, rf_tpr,
         label=f"Random Forest AUC={rf_auc:.2f}")

plt.plot(gb_fpr, gb_tpr,
         label=f"Gradient Boosting AUC={gb_auc:.2f}")

plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()

plt.savefig("roc_curve.png")
plt.show()

print("Random Forest AUC:", rf_auc)
print("Gradient Boosting AUC:", gb_auc)
print("Model Evaluation Completed!")

# FEATURE IMPORTANCE

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

importance = pd.DataFrame({
    'Feature': data.drop('Loan_Status', axis=1).columns,
    'Importance': rf.feature_importances_
})

importance = importance.sort_values(
    by='Importance', ascending=False
)

print("\nTop 15 Important Features:")
print(importance.head(15))

plt.figure(figsize=(10,6))
sns.barplot(
    data=importance.head(15),
    x='Importance',
    y='Feature'
)

plt.title("Top 15 Feature Importance")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()

print("Feature Importance Completed!")

# SAVE MODEL

import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(rf, "models/loan_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nBest Model Saved Successfully!")
