
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load saved model and scaler
model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/scaler.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    # Get user inputs
    gender = int(request.form['Gender'])
    married = int(request.form['Married'])
    dependents = int(request.form['Dependents'])
    education = int(request.form['Education'])
    self_employed = int(request.form['Self_Employed'])

    applicant_income = float(request.form['ApplicantIncome'])
    coapplicant_income = float(request.form['CoapplicantIncome'])
    loan_amount = float(request.form['LoanAmount'])
    loan_term = float(request.form['Loan_Amount_Term'])
    credit_history = int(request.form['Credit_History'])
    property_area = int(request.form['Property_Area'])

    total_income = applicant_income + coapplicant_income

    # Original features
    features = {
        'Gender': gender,
        'Married': married,
        'Dependents': dependents,
        'Education': education,
        'Self_Employed': self_employed,
        'ApplicantIncome': applicant_income,
        'CoapplicantIncome': coapplicant_income,
        'LoanAmount': loan_amount,
        'Loan_Amount_Term': loan_term,
        'Credit_History': credit_history,
        'Property_Area': property_area,

        # Engineered features
        'total_income': total_income,
        'income_diff': abs(applicant_income - coapplicant_income),
        'income_ratio': applicant_income / (coapplicant_income + 1),
        'income_log': np.log1p(applicant_income),
        'total_income_log': np.log1p(total_income),
        'loan_log': np.log1p(loan_amount),
        'loan_sqrt': np.sqrt(loan_amount),
        'loan_to_income_ratio': loan_amount / (total_income + 1),
        'loan_to_total_income': loan_amount / (total_income + 1),
        'loan_per_person': loan_amount / (dependents + 1),
        'credit_with_income': credit_history * total_income,
        'credit_with_loan': credit_history * loan_amount,
        'has_dependents': int(dependents != 0),
        'is_married': married,
        'is_graduate': education,
        'self_employed_flag': self_employed,
        'income_loan_product': applicant_income * loan_amount,
        'applicant_income_squared': applicant_income ** 2,
        'coapplicant_income_squared': coapplicant_income ** 2,
        'loan_term_log': np.log1p(loan_term),
        'income_per_dependent': total_income / (dependents + 1),
        'property_rural': int(property_area == 0),
        'property_urban': int(property_area == 2),
        'property_semiurban': int(property_area == 1)
    }

    # Match training feature order
    input_df = pd.DataFrame([features])
    input_df = input_df.reindex(
        columns=scaler.feature_names_in_
    )

    # Scale input
    scaled_input = scaler.transform(input_df)

    # Predict
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        result = "Loan Approved"
    else:
        result = "Loan Not Approved"

    return render_template(
        'index.html',
        prediction=result
    )


if __name__ == '__main__':
    app.run(debug=True)
