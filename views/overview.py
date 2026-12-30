import streamlit as st

from mlops_lab.client import api_url
from mlops_lab.web import predict_with_saved_model

st.title("Carbon monoxide estimator")
st.write(
    "Estimates the hourly CO concentration (mg/m³) from five low-cost gas sensors, the weather "
    "and the hour. The model was trained on the UCI Air Quality dataset."
)
st.caption(
    f"Predictions come from the API at {api_url()}."
    if api_url()
    else "Predictions come from the model file in this app (API_URL is not set)."
)
predict_with_saved_model("regression", unit="mg/m³")
st.caption(
    "Coursework demonstration. Do not use it for health or safety decisions. "
    "To train on another dataset, open a page under “Use your own data”."
)
