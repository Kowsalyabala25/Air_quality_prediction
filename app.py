import streamlit as st
import pandas as pd
import numpy as np
from xgboost import XGBRegressor

st.set_page_config(page_title="AQI Dashboard", layout="wide")

# -------- STYLE --------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #1f4037, #99f2c8);
}
h1, h2, h3 {
    color: #0a2e36;
    text-align: center;
}
.block-container {
    background-color: rgba(255,255,255,0.9);
    padding: 20px;
    border-radius: 15px;
}
</style>
""", unsafe_allow_html=True)

# -------- SIDEBAR --------
st.sidebar.title("🌍 AQI Dashboard")

menu = st.sidebar.radio(
    "Navigation",
    ["📂 Upload Dataset", "📊 Dashboard", "🔧 Admin Panel"]
)

# -------- UPLOAD DATASET --------
if menu == "📂 Upload Dataset":

    st.title("📂 Upload Dataset")

    uploaded_file = st.file_uploader("Upload Air Quality Dataset", type=["csv"])

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip().str.lower()

        st.success("✅ Dataset Uploaded Successfully!")

        st.session_state['data'] = df

# -------- DASHBOARD --------
elif menu == "📊 Dashboard":

    st.title("📊 AQI Dashboard")

    if 'data' in st.session_state:

        df = st.session_state['data']

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        pollutant = st.selectbox(
            "Select Pollutant",
            ["pm10","pm2.5","co","no2"]
        )

        st.subheader("📈 Pollution Trend")
        st.line_chart(df[pollutant])

        st.subheader("⚠ AQI Threshold")
        threshold = st.slider("Set AQI Threshold", 0, 500, 100)

        if 'aqi' in df.columns:
            if df['aqi'].max() > threshold:
                st.warning("🚨 High AQI Detected!")
            else:
                st.success("✅ AQI is Safe")

        # MODEL
        if all(col in df.columns for col in ['pm10','pm2.5','co','no2','aqi']):

            X = df[['pm10','pm2.5','co','no2']]
            y = df['aqi']

            model = XGBRegressor()
            model.fit(X,y)

            st.subheader("🔮 AQI Prediction")

            col1,col2 = st.columns(2)

            with col1:
                pm10 = st.number_input("PM10",0.0,500.0,100.0)
                pm25 = st.number_input("PM2.5",0.0,500.0,80.0)

            with col2:
                co = st.number_input("CO",0.0,50.0,1.0)
                no2 = st.number_input("NO2",0.0,200.0,40.0)

            if st.button("🚀 Predict AQI"):

                input_data = np.array([[pm10,pm25,co,no2]])
                prediction = model.predict(input_data)[0]

                st.subheader(f"📢 Predicted AQI: {round(prediction,2)}")

                if prediction <= 50:
                    st.success("😊 Good")
                elif prediction <= 100:
                    st.info("😐 Moderate")
                elif prediction <= 200:
                    st.warning("😷 Poor")
                elif prediction <= 300:
                    st.error("😨 Very Poor")
                else:
                    st.error("🚨 Severe")

    else:
        st.warning("⚠ Please upload dataset first in 'Upload Dataset'")

# -------- ADMIN PANEL --------
elif menu == "🔧 Admin Panel":

    st.title("🔧 Admin Panel")

    if 'data' in st.session_state:

        st.write("Upload dataset for retraining the model")

        new_file = st.file_uploader("Upload Dataset for Retraining", type=["csv"])

        if new_file is not None:

            new_df = pd.read_csv(new_file)
            new_df.columns = new_df.columns.str.strip().str.lower()

            if all(col in new_df.columns for col in ['pm10','pm2.5','co','no2','aqi']):

                X_new = new_df[['pm10','pm2.5','co','no2']]
                y_new = new_df['aqi']

                model = XGBRegressor()
                model.fit(X_new,y_new)

                st.success("✅ Model Retrained Successfully!")

    else:
        st.warning("⚠ Upload dataset first in 'Upload Dataset'")
