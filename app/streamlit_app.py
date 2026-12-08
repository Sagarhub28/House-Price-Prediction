import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from src.inference import predict, load_artifacts
from src.config import METRICS_PATH

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 House Price Prediction")
st.caption("Machine-learning estimate based on the supplied sample dataset.")
try:
    model, metadata = load_artifacts()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.info(f"Model: {metadata['selected_model']} · Version: {metadata['model_version']}")
with st.form("prediction_form"):
    area = st.number_input("Area (dataset units)", min_value=1, max_value=100000, value=1800, step=50)
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2)
    age = st.number_input("Property age (years)", min_value=0, max_value=200, value=10)
    location = st.selectbox("Location", ["City Center", "Suburb", "Rural"])
    property_type = st.selectbox("Property type", ["Apartment", "House", "Villa"])
    submitted = st.form_submit_button("Predict house price", type="primary")
if submitted:
    try:
        result = predict({"Area": area, "Bedrooms": bedrooms, "Bathrooms": bathrooms,
                          "Age": age, "Location": location, "Property_Type": property_type},
                         model=model, metadata=metadata)
        st.metric("Estimated price", f"₹{result['predicted_price']:,.0f}")
        st.caption(f"Indicative residual range: ₹{result['indicative_lower']:,.0f} – ₹{result['indicative_upper']:,.0f}")
        st.caption("The range is an empirical residual-based indication, not a guaranteed confidence interval.")
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))
st.divider()
st.caption("For educational use only. Actual property values depend on market conditions and additional factors.")
