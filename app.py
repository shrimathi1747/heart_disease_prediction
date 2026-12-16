# app.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
import pickle

# ---------------------------
# Load dataset
# ---------------------------
df = pd.read_csv("health_data.csv")
df = df.dropna()

# Encode gender (assuming 1=male, 2=female in dataset)
le = LabelEncoder()
df['gender'] = le.fit_transform(df['gender'])

# ---------------------------
# Features and target
# ---------------------------
X = df[['gender', 'height', 'weight', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active']]
y = df['cardio']

# ---------------------------
# Split data
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# Train model
# ---------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open('heart_model.pkl', 'wb'))

# ---------------------------
# Model evaluation
# ---------------------------
y_pred = model.predict(X_test)

st.write("### Model Evaluation")
st.text(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
st.subheader("Confusion Matrix")
st.pyplot(fig)

# ---------------------------
# Streamlit app interface
# ---------------------------
st.title("❤️ Heart Health Predictor")

gender_input = st.selectbox("Gender", ["Male", "Female"])
gender_val = 0 if gender_input == "Male" else 1

height_input = st.number_input("Height (cm)", 100, 250, 170)
weight_input = st.number_input("Weight (kg)", 30, 200, 70)
ap_hi_input = st.number_input("Systolic BP (ap_hi)", 80, 250, 120)
ap_lo_input = st.number_input("Diastolic BP (ap_lo)", 50, 180, 80)
chol_input = st.selectbox("Cholesterol (1=normal, 2=above normal, 3=well above normal)", [1, 2, 3])
gluc_input = st.selectbox("Glucose (1=normal, 2=above normal, 3=well above normal)", [1, 2, 3])
smoke_input = st.selectbox("Smoke (0=no, 1=yes)", [0, 1])
alco_input = st.selectbox("Alcohol (0=no, 1=yes)", [0, 1])
active_input = st.selectbox("Physical activity (0=no, 1=yes)", [0, 1])

if st.button("Predict"):
    features = np.array([[gender_val, height_input, weight_input, ap_hi_input, ap_lo_input,
                          chol_input, gluc_input, smoke_input, alco_input, active_input]])
    prediction = model.predict(features)[0]
    if prediction == 1:
        st.error("⚠️ High risk of heart problem. Consult a doctor!")
    else:
        st.success("✅ Low risk of heart problem. Keep a healthy lifestyle!")

# ---------------------------
# Example chart
# ---------------------------
st.subheader("Systolic BP Distribution")
fig2, ax2 = plt.subplots()
ax2.hist(df['ap_hi'], bins=30, color='lightcoral')
ax2.set_xlabel("Systolic BP")
ax2.set_ylabel("Frequency")
ax2.set_title("Systolic BP Distribution")
st.pyplot(fig2)
