import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ============================================================
# CONFIG
# ============================================================
st.set_page_config(
    page_title="Fraud Detection - Insurance Claim",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = "pipe_best_2026_04_20_16_35.pkl"

# ============================================================
# CATEGORICAL OPTIONS
# ============================================================
OPTIONS = {
    "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "DayOfWeek": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "Make": [
        "Accura", "BMW", "Chevrolet", "Dodge", "Ferrari", "Ford", "Honda",
        "Jaguar", "Lexus", "Mazda", "Mecedes", "Mercury", "Nisson",
        "Pontiac", "Porche", "Saab", "Saturn", "Toyota", "VW",
    ],
    "AccidentArea": ["Urban", "Rural"],
    "DayOfWeekClaimed": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "0"],
    "MonthClaimed": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "0"],
    "Sex": ["Male", "Female"],
    "MaritalStatus": ["Single", "Married", "Widow", "Divorced"],
    "Fault": ["Policy Holder", "Third Party"],
    "PolicyType": [
        "Sport - Liability", "Sport - Collision", "Sport - All Perils",
        "Sedan - Liability", "Sedan - Collision", "Sedan - All Perils",
        "Utility - Liability", "Utility - Collision", "Utility - All Perils",
    ],
    "VehicleCategory": ["Sport", "Sedan", "Utility"],
    "VehiclePrice": [
        "less than 20000", "20000 to 29000", "30000 to 39000",
        "40000 to 59000", "60000 to 69000", "more than 69000",
    ],
    "Days_Policy_Accident": ["none", "1 to 7", "8 to 15", "15 to 30", "more than 30"],
    "Days_Policy_Claim": ["none", "8 to 15", "15 to 30", "more than 30"],
    "PastNumberOfClaims": ["none", "1", "2 to 4", "more than 4"],
    "AgeOfVehicle": ["new", "2 years", "3 years", "4 years", "5 years", "6 years", "7 years", "more than 7"],
    "AgeOfPolicyHolder": [
        "16 to 17", "18 to 20", "21 to 25", "26 to 30", "31 to 35",
        "36 to 40", "41 to 50", "51 to 65", "over 65",
    ],
    "PoliceReportFiled": ["No", "Yes"],
    "WitnessPresent": ["No", "Yes"],
    "AgentType": ["External", "Internal"],
    "NumberOfSuppliments": ["none", "1 to 2", "3 to 5", "more than 5"],
    "AddressChange_Claim": ["no change", "under 6 months", "1 year", "2 to 3 years", "4 to 8 years"],
    "NumberOfCars": ["1 vehicle", "2 vehicles", "3 to 4", "5 to 8", "more than 8"],
    "BasePolicy": ["Liability", "Collision", "All Perils"],
}

# ============================================================
# LOAD MODEL
# ============================================================
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .block-container { max-width: 1100px; }
    div[data-testid="stExpander"] {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
    .result-fraud {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
        border-left: 5px solid #ff4b4b;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
    .result-legit {
        background: linear-gradient(135deg, #21c35422, #21c35411);
        border-left: 5px solid #21c354;
        padding: 1.2rem 1.5rem;
        border-radius: 8px;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HEADER
# ============================================================
st.title("🛡️ Insurance Claim Fraud Detection")
st.caption("Prediksi potensi fraud pada klaim asuransi kendaraan menggunakan model XGBoost + Tuned Threshold.")

st.divider()

# ============================================================
# INPUT FORM
# ============================================================

# --- Group 1: Informasi Polis ---
with st.expander("📋 **Informasi Polis**", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        PolicyNumber = st.number_input("Policy Number", min_value=1, value=1, step=1)
    with col2:
        BasePolicy = st.selectbox("Base Policy", OPTIONS["BasePolicy"])
    with col3:
        PolicyType = st.selectbox("Policy Type", OPTIONS["PolicyType"])
    with col4:
        Deductible = st.selectbox("Deductible", [300, 400, 500, 700])

    col5, col6, col7, col8 = st.columns(4)
    with col5:
        Days_Policy_Accident = st.selectbox("Days: Policy → Accident", OPTIONS["Days_Policy_Accident"])
    with col6:
        Days_Policy_Claim = st.selectbox("Days: Policy → Claim", OPTIONS["Days_Policy_Claim"])
    with col7:
        AgentType = st.selectbox("Agent Type", OPTIONS["AgentType"])
    with col8:
        NumberOfSuppliments = st.selectbox("Number of Suppliments", OPTIONS["NumberOfSuppliments"])

# --- Group 2: Informasi Pemegang Polis ---
with st.expander("👤 **Informasi Pemegang Polis**", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        Sex = st.selectbox("Sex", OPTIONS["Sex"])
    with col2:
        MaritalStatus = st.selectbox("Marital Status", OPTIONS["MaritalStatus"])
    with col3:
        Age = st.number_input("Age", min_value=16, max_value=100, value=30)
    with col4:
        AgeOfPolicyHolder = st.selectbox("Age Group of Policy Holder", OPTIONS["AgeOfPolicyHolder"])

    col5, col6, col7 = st.columns(3)
    with col5:
        DriverRating = st.selectbox("Driver Rating", [1, 2, 3, 4])
    with col6:
        PastNumberOfClaims = st.selectbox("Past Number of Claims", OPTIONS["PastNumberOfClaims"])
    with col7:
        AddressChange_Claim = st.selectbox("Address Change (Claim)", OPTIONS["AddressChange_Claim"])

# --- Group 3: Informasi Kendaraan ---
with st.expander("🚗 **Informasi Kendaraan**", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        Make = st.selectbox("Make (Brand)", OPTIONS["Make"])
    with col2:
        VehicleCategory = st.selectbox("Vehicle Category", OPTIONS["VehicleCategory"])
    with col3:
        VehiclePrice = st.selectbox("Vehicle Price", OPTIONS["VehiclePrice"])
    with col4:
        AgeOfVehicle = st.selectbox("Age of Vehicle", OPTIONS["AgeOfVehicle"])

    col5, col6 = st.columns(2)
    with col5:
        Year = st.number_input("Year", min_value=1990, max_value=2026, value=1994)
    with col6:
        NumberOfCars = st.selectbox("Number of Cars", OPTIONS["NumberOfCars"])

# --- Group 4: Informasi Kecelakaan ---
with st.expander("💥 **Informasi Kecelakaan**", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        Month = st.selectbox("Month of Accident", OPTIONS["Month"])
    with col2:
        WeekOfMonth = st.number_input("Week of Month (Accident)", min_value=1, max_value=5, value=1)
    with col3:
        DayOfWeek = st.selectbox("Day of Week (Accident)", OPTIONS["DayOfWeek"])
    with col4:
        AccidentArea = st.selectbox("Accident Area", OPTIONS["AccidentArea"])

    col5, col6 = st.columns(2)
    with col5:
        Fault = st.selectbox("Fault", OPTIONS["Fault"])
    with col6:
        RepNumber = st.number_input("Rep Number", min_value=1, max_value=20, value=1)

# --- Group 5: Informasi Klaim ---
with st.expander("📝 **Informasi Klaim**", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        MonthClaimed = st.selectbox("Month Claimed", OPTIONS["MonthClaimed"])
    with col2:
        WeekOfMonthClaimed = st.number_input("Week of Month (Claimed)", min_value=1, max_value=5, value=1)
    with col3:
        DayOfWeekClaimed = st.selectbox("Day of Week (Claimed)", OPTIONS["DayOfWeekClaimed"])

# --- Group 6: Investigasi ---
with st.expander("🔍 **Informasi Investigasi**", expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        PoliceReportFiled = st.selectbox("Police Report Filed", OPTIONS["PoliceReportFiled"])
    with col2:
        WitnessPresent = st.selectbox("Witness Present", OPTIONS["WitnessPresent"])


# ============================================================
# BUILD INPUT DATAFRAME
# ============================================================
# Column order must match training data
input_data = pd.DataFrame([{
    "Month": Month,
    "WeekOfMonth": WeekOfMonth,
    "DayOfWeek": DayOfWeek,
    "Make": Make,
    "AccidentArea": AccidentArea,
    "DayOfWeekClaimed": DayOfWeekClaimed,
    "MonthClaimed": MonthClaimed,
    "WeekOfMonthClaimed": WeekOfMonthClaimed,
    "Sex": Sex,
    "MaritalStatus": MaritalStatus,
    "Age": Age,
    "Fault": Fault,
    "PolicyType": PolicyType,
    "VehicleCategory": VehicleCategory,
    "VehiclePrice": VehiclePrice,
    "PolicyNumber": PolicyNumber,
    "RepNumber": RepNumber,
    "Deductible": Deductible,
    "DriverRating": DriverRating,
    "Days_Policy_Accident": Days_Policy_Accident,
    "Days_Policy_Claim": Days_Policy_Claim,
    "PastNumberOfClaims": PastNumberOfClaims,
    "AgeOfVehicle": AgeOfVehicle,
    "AgeOfPolicyHolder": AgeOfPolicyHolder,
    "PoliceReportFiled": PoliceReportFiled,
    "WitnessPresent": WitnessPresent,
    "AgentType": AgentType,
    "NumberOfSuppliments": NumberOfSuppliments,
    "AddressChange_Claim": AddressChange_Claim,
    "NumberOfCars": NumberOfCars,
    "Year": Year,
    "BasePolicy": BasePolicy,
}])

# ============================================================
# PREDICTION
# ============================================================
st.divider()

if st.button("🔎 Prediksi Fraud", type="primary", use_container_width=True):
    try:
        model = load_model()

        prediction = model.predict(input_data)[0]

        # Attempt to get probability from the inner estimator
        try:
            proba = model.estimator_.predict_proba(input_data)[0]
            prob_fraud = proba[1]
            prob_legit = proba[0]
            show_proba = True
        except Exception:
            show_proba = False

        if prediction == 1:
            st.markdown(
                '<div class="result-fraud">'
                '<h3 style="margin:0;color:#ff4b4b;">⚠️ FRAUD TERDETEKSI</h3>'
                '<p style="margin:0.5rem 0 0 0;">Model memprediksi klaim ini <b>berpotensi fraud</b>.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-legit">'
                '<h3 style="margin:0;color:#21c354;">✅ LEGITIMATE</h3>'
                '<p style="margin:0.5rem 0 0 0;">Model memprediksi klaim ini <b>legitimate (tidak fraud)</b>.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        if show_proba:
            st.markdown("#### Probabilitas")
            prob_col1, prob_col2 = st.columns(2)
            with prob_col1:
                st.metric("Probabilitas Fraud", f"{prob_fraud:.2%}")
            with prob_col2:
                st.metric("Probabilitas Legitimate", f"{prob_legit:.2%}")

        # Show input summary
        with st.expander("📊 Ringkasan Input Data"):
            st.dataframe(input_data.T.rename(columns={0: "Value"}), use_container_width=True)

    except FileNotFoundError:
        st.error(
            f"❌ File model `{MODEL_PATH}` tidak ditemukan. "
            "Pastikan file `.pkl` berada di direktori yang sama dengan `app.py`."
        )
    except Exception as e:
        st.error(f"❌ Terjadi error saat prediksi: {e}")