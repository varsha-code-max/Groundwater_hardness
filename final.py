import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('hydro_model.pkl')
scaler = joblib.load('scaler.pkl')

st.title("💧 Hydro Water Prediction System (6-Feature Model)")
st.write("Predicts Total Hardness (T.H) using 6 key water parameters.")

# Input fields
pH = st.number_input("pH", 0.0, 14.0, 7.0)
EC = st.number_input("Electrical Conductivity (E.C)", 0.0, 2000.0, 500.0)
TDS = st.number_input("Total Dissolved Solids (TDS)", 0.0, 2000.0, 300.0)
Na = st.number_input("Sodium (Na)", 0.0, 500.0, 90.0)
K = st.number_input("Potassium (K)", 0.0, 100.0, 10.0)
Ca = st.number_input("Calcium (Ca)", 0.0, 500.0, 60.0)

if st.button("🔮 Predict"):
    try:
        input_data = np.array([[pH, EC, TDS, Na, K, Ca]])
        scaled = scaler.transform(input_data)
        prediction = model.predict(scaled)[0]

        st.success(f"Predicted Total Hardness (T.H): {prediction:.2f} mg/L")

        # Water quality interpretation
        if prediction < 150:
            st.info("💧 Water Quality: Soft")
        elif prediction < 300:
            st.warning("💧 Water Quality: Moderately Hard")
        else:
            st.error("💧 Water Quality: Hard")

    except Exception as e:
        st.error(f"Error during prediction: {e}")

st.caption("Created with ❤️ using Streamlit and Machine Learning")
