import streamlit as st
import requests
from PIL import Image

st.title("Brain Tumor Diagnostic Assistant")
uploaded_file = st.file_uploader("Upload an MRI scan", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, "Uploaded Scan")
    if st.button ("Run Diagonsis"):
        bytes = uploaded_file.getvalue()
        payload = {"file": bytes}
        response = requests.post(url="http://127.0.0.1:8000/predict", files=payload)
        result = response.json()
        st.success(f"Diagnosis: {result['Prediction']}")


