import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt
import os

@st.cache_resource
def load_lstm_model():
    model_path = "lstm_model.h5"
    scaler_path = "scaler.pkl"

    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        st.error("❌ لم يتم العثور على النموذج أو المعالج!")
        st.stop()

    model = load_model(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

model, scaler = load_lstm_model()

st.title("📈 تنبؤ السلاسل الزمنية باستخدام LSTM")
st.write("أدخل القيم السابقة (30 يومًا) للتنبؤ باليوم التالي:")

# إدخال القيم
values = []
for i in range(30):
    val = st.number_input(f"اليوم {i+1}", value=10.0, key=f"day_{i}")
    values.append(val)

if st.button("التنبؤ"):
    # تحضير البيانات
    input_seq = np.array(values).reshape(1, 30, 1)
    input_scaled = scaler.transform(input_seq.reshape(-1, 1)).reshape(1, 30, 1)

    # التنبؤ
    prediction_scaled = model.predict(input_scaled)[0][0]
    prediction = scaler.inverse_transform([[prediction_scaled]])[0][0]

    st.success(f"القيمة المتوقعة للغد: {prediction:.2f}°C")

    # رسم التنبؤ
    plt.figure(figsize=(10, 4))
    plt.plot(values, label="القيم السابقة", marker='o')
    plt.axhline(y=prediction, color='r', linestyle='--', label=f"التنبؤ: {prediction:.2f}")
    plt.title("التنبؤ مقابل القيم السابقة")
    plt.legend()
    st.pyplot(plt)
