# 📊 Credit Scoring Model – Streamlit App

This Streamlit app predicts whether a person is **creditworthy** based on financial data using Machine Learning classification algorithms.

---

## 🎯 Objective

Predict a user's **creditworthiness** using past financial information such as income, debts, and late payments. The app allows:
- Uploading a CSV file
- Feature engineering from raw financial data
- Choosing between classification models
- Viewing evaluation metrics like Precision, Recall, F1-Score, and ROC-AUC

---

## 🧠 Features Used

**Original columns:**
- `income`
- `debts`
- `late_payments`
- `creditworthy` (target column: Yes/No)

**Engineered features:**
- `debt_to_income` = debts / income
- `late_payment_risk` = late_payments / (debts + 1)
- `payment_burden` = late_payments × debt_to_income

---

## 🛠️ Models Included

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

## 📈 Evaluation Metrics Displayed

- Confusion Matrix
- Precision
- Recall
- F1 Score
- ROC AUC Score

TO run this app go to terminal and write as streamlit run credit_scoring_app.py

📚 Author

Bushra Batool