import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Planetary Defense System",
    page_icon="☄️",
    layout="wide"
)
st.markdown("""
<style>
div.stButton > button {
    background-color: #FFD700;
    color: black;
    width: 100%;
    height: 60px;
    font-size: 22px;
    font-weight: bold;
    border-radius: 10px;
    border: none;
}

div.stButton > button:hover {
    background-color: #FFC300;
    color: black;
}

/* Increase application font sizes */
.stApp {
    font-size: 18px;
}

h1 {
    font-size: 46px !important;
}

h2 {
    font-size: 32px !important;
}

h3 {
    font-size: 26px !important;
}

/* Sidebar headings and navigation */
section[data-testid="stSidebar"] h2 {
    font-size: 28px !important;
}

section[data-testid="stSidebar"] h3 {
    font-size: 24px !important;
}

section[data-testid="stSidebar"] div[role="radiogroup"] label p {
    font-size: 20px !important;
    font-weight: 600 !important;
}

/* Input labels and values */
.stNumberInput label,
.stSelectbox label {
    font-size: 18px !important;
}

.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    font-size: 18px !important;
}

/* General paragraph and text size */
.stMarkdown p,
.stText,
[data-testid="stCaptionContainer"] {
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center;">
        <h1>☄️ Planetary Defense System</h1>
        <p>An ML-based application for asteroid classification and diameter prediction.</p>
    </div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## ☄️ Planetary Defense")
st.sidebar.markdown("---")

st.sidebar.markdown("### Analytics Dashboard")

option = st.sidebar.radio(
    "Choose Prediction",
    ["🛡️ PHA Classification", "🌐 Diameter Prediction"],
    label_visibility="collapsed"
)

if option == "🛡️ PHA Classification":
    option = "PHA Classification"
else:
    option = "Asteroid Diameter Prediction"

# Load classification model
model_class = joblib.load("MODELS/random_forest_model.pkl")

# Load regression model
model_reg = joblib.load("MODELS/random_forest_regressor.pkl")

# Load preprocessing objects
class_imputer = joblib.load("MODELS/class_imputer.pkl")
reg_imputer = joblib.load("MODELS/reg_imputer.pkl")

label_encoder = joblib.load("MODELS/label_encoder.pkl")

class_scaler = joblib.load("MODELS/class_scaler.pkl")
reg_scaler = joblib.load("MODELS/reg_scaler.pkl")

# Load feature columns
class_features = joblib.load("MODELS/class_features.pkl")
reg_features = joblib.load("MODELS/reg_features.pkl")

if option == "PHA Classification":

    st.subheader("Potentially Hazardous Asteroid (PHA) Classification")

    col1, col2, col3 = st.columns(3)

    with col1:
        neo = st.selectbox("Near-Earth Object (NEO)", ["Y", "N"])
        H = st.number_input("Absolute Magnitude (H)", value=20.0)
        epoch = st.number_input("Epoch", value=2459000.0)
        e = st.number_input("Eccentricity (e)", value=0.1)
        a = st.number_input("Semi-major Axis (a)", value=1.5)

    with col2:
        q = st.number_input("Perihelion Distance (q)", value=1.0)
        i = st.number_input("Inclination (i)", value=5.0)
        om = st.number_input("Longitude of Ascending Node (om)", value=100.0)
        w = st.number_input("Argument of Perihelion (w)", value=150.0)
        ma = st.number_input("Mean Anomaly (ma)", value=50.0)

    with col3:
        ad = st.number_input("Aphelion Distance (ad)", value=2.0)
        n = st.number_input("Mean Motion (n)", value=0.5)
        tp = st.number_input("Time of Perihelion (tp)", value=2459000.0)
        per = st.number_input("Orbital Period (per)", value=500.0)
        per_y = st.number_input("Orbital Period in Years (per_y)", value=1.37)
        tp_cal = st.number_input("Time of Perihelion Calendar (tp_cal)", value=0.0)

    moid = st.number_input("Minimum Orbit Intersection Distance (moid)", value=0.1)
    moid_ld = st.number_input("MOID in Lunar Distance (moid_ld)", value=10.0)
    rms = st.number_input("RMS", value=0.5)

    asteroid_class = st.selectbox(
        "Asteroid Class",
        ["AMO", "APO", "AST", "ATE", "CEN", "IEO",
         "IMB", "MBA", "MCA", "OMB", "TJN", "TNO"]
    )

    if st.button("🚀 Predict PHA", use_container_width=True, type="primary"):

        input_data = pd.DataFrame([{
            'neo': neo,
            'H': H,
            'epoch': epoch,
            'e': e,
            'a': a,
            'q': q,
            'i': i,
            'om': om,
            'w': w,
            'ma': ma,
            'ad': ad,
            'n': n,
            'tp': tp,
            'tp_cal': tp_cal,
            'per': per,
            'per_y': per_y,
            'moid': moid,
            'moid_ld': moid_ld,
            'rms': rms
        }])

        # Encode NEO column
        input_data['neo'] = label_encoder.transform(input_data['neo'])

        # Add asteroid class
        input_data['class'] = asteroid_class

        # One-Hot Encoding
        input_data = pd.get_dummies(
            input_data,
            columns=['class'],
            dtype=int
        )

        # Match training features
        input_data = input_data.reindex(
            columns=class_features,
            fill_value=0
        )

        continuous_cols_class = [
            'H', 'epoch', 'e', 'a', 'q', 'i', 'om', 'w',
            'ma', 'ad', 'n', 'tp', 'tp_cal', 'per',
            'per_y', 'moid', 'moid_ld', 'rms'
        ]

        # Scale continuous features
        input_data[continuous_cols_class] = class_scaler.transform(
            input_data[continuous_cols_class]
        )

        # Predict PHA
        prediction = model_class.predict(input_data)

        # Display prediction
        st.subheader("Prediction Result")

        st.markdown(
            f"""
            <div style="
                background-color: #1e2b3d;
                padding: 50px;
                border-radius: 20px;
                text-align: center;
                margin-top: 20px;
            ">
                <h1 style="color: white; font-size: 40px;">
                    Prediction Result
                </h1>
                <h1 style="
                    color: #c084fc;
                    font-size: 42px;
                    margin-top: 35px;
                ">
                    {
                        "Potentially Hazardous Asteroid"
                        if prediction[0] == 'Y'
                        else "Non-Potentially Hazardous Asteroid"
                    }
                </h1>
            </div>
            """,
            unsafe_allow_html=True
        )
else:
    st.subheader("Asteroid Diameter Prediction")
    st.markdown("### Asteroid Parameters")

    col1, col2, col3 = st.columns(3)

    with col1:
        neo = st.selectbox("Near-Earth Object (NEO)", ["Y", "N"], key="reg_neo")
        H = st.number_input("Absolute Magnitude (H)", value=20.0, key="reg_H")
        albedo = st.number_input("Albedo", value=0.15, key="reg_albedo")
        epoch = st.number_input("Epoch", value=2459000.0, key="reg_epoch")
        e = st.number_input("Eccentricity (e)", value=0.1, key="reg_e")
        a = st.number_input("Semi-major Axis (a)", value=1.5, key="reg_a")
        q = st.number_input("Perihelion Distance (q)", value=1.0, key="reg_q")

    with col2:
        i = st.number_input("Inclination (i)", value=5.0, key="reg_i")
        om = st.number_input("Longitude of Ascending Node (om)", value=100.0, key="reg_om")
        w = st.number_input("Argument of Perihelion (w)", value=150.0, key="reg_w")
        ma = st.number_input("Mean Anomaly (ma)", value=50.0, key="reg_ma")
        ad = st.number_input("Aphelion Distance (ad)", value=2.0, key="reg_ad")
        n = st.number_input("Mean Motion (n)", value=0.5, key="reg_n")
        tp = st.number_input("Time of Perihelion (tp)", value=2459000.0, key="reg_tp")

    with col3:
        tp_cal = st.number_input("Time of Perihelion Calendar (tp_cal)", value=0.0, key="reg_tp_cal")
        per = st.number_input("Orbital Period (per)", value=500.0, key="reg_per")
        per_y = st.number_input("Orbital Period in Years (per_y)", value=1.37, key="reg_per_y")
        moid = st.number_input("Minimum Orbit Intersection Distance (moid)", value=0.1, key="reg_moid")
        moid_ld = st.number_input("MOID in Lunar Distance (moid_ld)", value=10.0, key="reg_moid_ld")
        rms = st.number_input("RMS", value=0.5, key="reg_rms")

        asteroid_class = st.selectbox(
            "Asteroid Class",
            ["AMO", "APO", "AST", "ATE", "CEN", "IEO",
             "IMB", "MBA", "MCA", "OMB", "TJN", "TNO"],
            key="reg_class"
        )

    if st.button("🔭 Predict Diameter", use_container_width=True, type="primary"):

        input_data = pd.DataFrame([{
            'neo': neo,
            'H': H,
            'albedo': albedo,
            'epoch': epoch,
            'e': e,
            'a': a,
            'q': q,
            'i': i,
            'om': om,
            'w': w,
            'ma': ma,
            'ad': ad,
            'n': n,
            'tp': tp,
            'tp_cal': tp_cal,
            'per': per,
            'per_y': per_y,
            'moid': moid,
            'moid_ld': moid_ld,
            'rms': rms
        }])

        # Encode NEO
        input_data['neo'] = label_encoder.transform(input_data['neo'])

        # Add asteroid class
        input_data['class'] = asteroid_class

        # One-Hot Encoding
        input_data = pd.get_dummies(
            input_data,
            columns=['class'],
            dtype=int
        )

        # Match training features
        input_data = input_data.reindex(
            columns=reg_features,
            fill_value=0
        )

        # Impute missing values
        input_data[['H', 'albedo']] = reg_imputer.transform(
            input_data[['H', 'albedo']]
        )

        # Scale continuous columns
        continuous_cols_reg = [
            'H', 'albedo', 'epoch', 'e', 'a', 'q', 'i', 'om', 'w',
            'ma', 'ad', 'n', 'tp', 'tp_cal', 'per', 'per_y',
            'moid', 'moid_ld', 'rms'
        ]

        input_data[continuous_cols_reg] = reg_scaler.transform(
            input_data[continuous_cols_reg]
        )

        # Predict diameter
        prediction = model_reg.predict(input_data)

        # Display result
        st.markdown(
            f"""
            <div style="
                background-color: #1e2b3d;
                padding: 50px;
                border-radius: 20px;
                text-align: center;
                margin-top: 20px;
            ">
                <h1 style="color: white; font-size: 40px;">
                    Prediction Result
                </h1>
                <h1 style="
                    color: #c084fc;
                    font-size: 42px;
                    margin-top: 35px;
                ">
                    {prediction[0]:.4f}
                </h1>
                <p style="color: white; font-size: 18px;">
                    Predicted Asteroid Diameter
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
