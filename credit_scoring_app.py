import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix, classification_report, 
    precision_score, recall_score, f1_score, roc_auc_score
)


st.title("📊 Credit Scoring Model - Streamlit App")
st.write("Predict an individual's creditworthiness using Machine Learning.")

uploaded_file = st.file_uploader("Upload your credit dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ File uploaded successfully.")
else:
    st.info("ℹ️ No file uploaded. Using sample data.")
    df = pd.DataFrame({
        'income': [30000, 20000, 50000, 40000, 10000],
        'debts': [2000, 15000, 5000, 10000, 3000],
        'late_payments': [0, 3, 1, 2, 5],
        'creditworthy': ['Yes', 'No', 'Yes', 'Yes', 'No']
    })


df['creditworthy'] = df['creditworthy'].map({'Yes': 1, 'No': 0})


df['debt_to_income'] = df['debts'] / df['income']
df['late_payment_risk'] = df['late_payments'] / (df['debts'] + 1) 
df['payment_burden'] = df['late_payments'] * df['debt_to_income']


st.subheader("📄 Dataset Preview")
st.dataframe(df)

X = df.drop('creditworthy', axis=1)
y = df['creditworthy']


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


st.subheader("🧠 Choose a Classifier")
model_choice = st.selectbox("Select Classifier",("Logistic Regression", "Decision Tree", "Random Forest")) 
                            

if model_choice == "Logistic Regression":
    model = LogisticRegression()
elif model_choice == "Decision Tree":
    model = DecisionTreeClassifier()
else:
    model = RandomForestClassifier()


model.fit(X_train, y_train)
y_pred = model.predict(X_test)


st.subheader("📈 Model Evaluation")

st.write("### 📌 Confusion Matrix")
st.write(confusion_matrix(y_test, y_pred))

st.write("### 🧪 Classification Metrics")
st.write(f"**Precision:** {precision_score(y_test, y_pred):.2f}")
st.write(f"**Recall:** {recall_score(y_test, y_pred):.2f}")
st.write(f"**F1-Score:** {f1_score(y_test, y_pred):.2f}")
st.write(f"**ROC AUC Score:** {roc_auc_score(y_test, y_pred):.2f}")
