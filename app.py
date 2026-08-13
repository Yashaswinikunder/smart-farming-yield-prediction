import streamlit as st
import pandas as pd
import joblib

# -------------------------
# Load trained model
# -------------------------
MODEL_PATH = "models/best_model.pkl"

@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except:
        st.warning("⚠️ No trained model found. Train first using notebooks.")
        return None

model = load_model()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="🌾 Smart Farming Yield Prediction", layout="wide")
st.title("🌾 Smart Farming Crop Yield Prediction")
st.markdown("Predict crop yield using farm conditions or batch CSV upload.")

# -------------------------
# Input method selection
# -------------------------
option = st.sidebar.radio("Choose Input Method:", ("Manual Input", "Upload CSV"))

# -------------------------
# Numeric features expected by model
# -------------------------
numeric_features = [
    "soil_moisture_%",
    "soil_pH",
    "temperature_C",
    "rainfall_mm",
    "humidity_%",
    "sunlight_hours",
    "pesticide_usage_ml",
    "total_days",
    "NDVI_index"
]

# -------------------------
# Manual Input
# -------------------------
if option == "Manual Input":
    st.subheader("📌 Enter Input Features")

    # Collect input values
    soil_moisture = st.number_input("Soil Moisture (%)", 0.0, 100.0, 30.0)
    soil_pH = st.number_input("Soil pH", 0.0, 14.0, 6.5)
    temperature = st.number_input("Temperature (°C)", -10.0, 50.0, 25.0)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)
    sunlight_hours = st.number_input("Sunlight Hours", 0.0, 24.0, 8.0)
    pesticide_usage = st.number_input("Pesticide Usage (ml)", 0.0, 500.0, 20.0)
    total_days = st.number_input("Total Days", 0, 365, 120)
    ndvi_index = st.number_input("NDVI Index", 0.0, 1.0, 0.6)

    # Generate dataframe every time input changes
    input_df = pd.DataFrame([{
        "soil_moisture_%": soil_moisture,
        "soil_pH": soil_pH,
        "temperature_C": temperature,
        "rainfall_mm": rainfall,
        "humidity_%": humidity,
        "sunlight_hours": sunlight_hours,
        "pesticide_usage_ml": pesticide_usage,
        "total_days": total_days,
        "NDVI_index": ndvi_index
    }])

    # Display current input live
    st.subheader("📄 Current Input Data")
    st.write(input_df)

    # Prediction button
    if model is not None and st.button("🔮 Predict Yield"):
        try:
            prediction = model.predict(input_df)[0]
            st.success(f"🌱 Predicted Crop Yield: **{prediction:.2f} kg/hectare**")
        except Exception as e:
            st.error(f"Error during prediction: {e}")

# -------------------------
# CSV Upload
# -------------------------
elif option == "Upload CSV":
    st.subheader("📂 Upload CSV for Batch Prediction")
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("📄 Uploaded Data Preview:", df.head())

        # Check if all required features exist
        missing_features = [f for f in numeric_features if f not in df.columns]
        if missing_features:
            st.error(f"Missing required columns: {missing_features}")
        else:
            if model is not None and st.button("🔮 Predict Batch Yields"):
                try:
                    predictions = model.predict(df[numeric_features])
                    df["Predicted_Yield"] = predictions
                    st.write("✅ Predictions Completed:")
                    st.dataframe(df)

                    # Download results
                    csv = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Predictions",
                        data=csv,
                        file_name="predicted_yields.csv",
                        mime="text/csv",
                    )
                except Exception as e:
                    st.error(f"Error during batch prediction: {e}")
