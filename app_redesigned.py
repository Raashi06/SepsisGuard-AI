import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from xgboost import XGBClassifier

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(page_title="SepsisGuard AI", page_icon="🩺", layout="wide")

# --------------------------------------------------
# CUSTOM UI THEME
# --------------------------------------------------
st.markdown("""
<style>
.stApp { background: #0b1220; color: #e7eef7; }
[data-testid="stSidebar"] { background: #101a2b; border-right: 1px solid #24344b; }
[data-testid="stMetric"] { background: #132238; border: 1px solid #243b55; padding: 16px; border-radius: 14px; }
[data-testid="stMetricLabel"] { color: #9fb4ca !important; }
[data-testid="stMetricValue"] { color: #f1f7ff !important; }
.block-container { padding-top: 1.6rem; }
.sg-hero { background: linear-gradient(120deg,#13283e,#0f3b45); border: 1px solid #245267; border-radius: 18px; padding: 22px 26px; margin-bottom: 18px; }
.sg-hero h1 { margin: 0; color: #eaf8ff; font-size: 2rem; }
.sg-hero p { color: #b7d5e4; margin: 6px 0 0 0; }
.sg-section { color: #e6f4ff; font-weight: 700; font-size: 1.15rem; margin: 0.5rem 0 0.7rem 0; }
.sg-note { color: #a7bfd2; font-size: 0.9rem; }
div[data-testid="stForm"] { background: #101d30; border: 1px solid #233951; padding: 16px; border-radius: 14px; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="sg-hero">
  <h1>🩺 SepsisGuard AI</h1>
  <p>AI-Based Sepsis Prediction & Monitoring System · Academic prototype</p>
</div>
""", unsafe_allow_html=True)
st.info("Academic prototype only. Model predictions are not medical diagnoses or treatment recommendations.")

# --------------------------------------------------
# MODEL FILE PATHS
# --------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "corrected_models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_corrected_v1.json")
IMPUTER_PATH = os.path.join(MODEL_DIR, "median_imputer.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "corrected_feature_names.txt")

RAW_FEATURES = [
    "Phosphate", "Platelets", "Creatinine", "WBC", "Magnesium", "HCO3",
    "BUN", "Chloride", "Hgb", "PaCO2", "BaseExcess", "Potassium", "pH",
    "Hct", "Glucose", "FiO2", "Temp", "Unit1", "DBP", "SBP", "O2Sat",
    "MAP", "Resp", "HR", "Hour", "Gender", "Age", "HospAdmTime", "ICULOS"
]
THRESHOLD = 0.50

@st.cache_resource
def load_artifacts():
    for path in [MODEL_PATH, IMPUTER_PATH, FEATURE_PATH]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")
    imputer = joblib.load(IMPUTER_PATH)
    with open(FEATURE_PATH, "r") as f:
        feature_names = [line.strip() for line in f if line.strip()]
    if feature_names != list(imputer.get_feature_names_out()):
        raise ValueError("Feature names do not match saved imputer.")
    if len(feature_names) != 53:
        raise ValueError("Expected 53 processed features.")
    model = XGBClassifier()
    model.load_model(MODEL_PATH)
    if list(model.get_booster().feature_names) != feature_names:
        raise ValueError("Model feature order does not match.")
    return model, imputer, feature_names

try:
    model, imputer, feature_names = load_artifacts()
    st.sidebar.success("Corrected model loaded")
except Exception as e:
    st.error(f"Could not load model files: {e}")
    st.stop()

# --------------------------------------------------
# PREDICTION FUNCTION (same verified processing logic)
# --------------------------------------------------
def prepare_and_predict(data):
    data = data.copy()
    for col in RAW_FEATURES:
        if col not in data.columns:
            data[col] = np.nan
    data[RAW_FEATURES] = data[RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    data["_original_order"] = np.arange(len(data))
    data = data.sort_values(["Patient_ID", "Hour"]).copy()
    data[RAW_FEATURES] = data.groupby("Patient_ID", sort=False)[RAW_FEATURES].ffill()
    X = imputer.transform(data[RAW_FEATURES])
    X = pd.DataFrame(X, columns=feature_names, index=data.index)
    probabilities = model.predict_proba(X)[:, 1]
    data["Model_Score"] = probabilities
    data["Prediction"] = np.where(probabilities >= THRESHOLD, "Positive prediction", "Negative prediction")
    return data.sort_values("_original_order").drop(columns=["_original_order"])

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------
page = st.sidebar.radio("Navigation", ["Overview", "CSV Monitoring", "Manual Entry", "Patient Explorer", "About Model"])
st.sidebar.markdown("---")
st.sidebar.caption("Threshold: 0.50 · 53 processed features")

# Session state for results
if "prediction_results" not in st.session_state:
    st.session_state.prediction_results = None
if "source_name" not in st.session_state:
    st.session_state.source_name = ""

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
if page == "Overview":
    st.markdown('<div class="sg-section">Dashboard Overview</div>', unsafe_allow_html=True)
    result = st.session_state.prediction_results
    if result is None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", "XGBoost")
        c2.metric("Decision Threshold", "0.50")
        c3.metric("Input Features", "29 raw / 53 processed")
        st.markdown("### Start a monitoring session")
        st.write("Upload patient monitoring data or enter one observation from the navigation panel.")
        st.markdown("**Recommended demo flow:** CSV Monitoring → run prediction → Overview → Patient Explorer.")
    else:
        positives = int((result["Prediction"] == "Positive prediction").sum())
        negatives = int(len(result) - positives)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Records Processed", f"{len(result):,}")
        c2.metric("Positive Predictions", f"{positives:,}")
        c3.metric("Negative Predictions", f"{negatives:,}")
        c4.metric("Positive Prediction Rate", f"{positives/len(result)*100:.1f}%" if len(result) else "0%")
        st.markdown("### Prediction distribution")
        chart_data = pd.DataFrame({"Prediction": ["Positive", "Negative"], "Records": [positives, negatives]})
        st.bar_chart(chart_data.set_index("Prediction"))
        st.markdown("### Model score distribution")
        st.histogram if False else None
        st.bar_chart(result["Model_Score"].value_counts(bins=10, sort=False).sort_index())
        st.caption(f"Latest results source: {st.session_state.source_name}")
        st.warning("Positive predictions are model outputs at the 0.50 threshold—not confirmed sepsis cases.")

# --------------------------------------------------
# CSV MONITORING
# --------------------------------------------------
elif page == "CSV Monitoring":
    st.markdown('<div class="sg-section">Patient Data Upload</div>', unsafe_allow_html=True)
    st.write("Upload a CSV containing `Patient_ID`, `Hour`, and available patient features.")
    st.caption("SepsisLabel is not required and is not used as a model input.")
    uploaded_file = st.file_uploader("Choose patient CSV", type=["csv"], key="monitor_upload")
    if uploaded_file is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_file)
            st.markdown("#### Data preview")
            st.dataframe(uploaded_df.head(8), use_container_width=True)
            missing_required = [c for c in ["Patient_ID", "Hour"] if c not in uploaded_df.columns]
            if missing_required:
                st.error("Missing required columns: " + ", ".join(missing_required))
            elif uploaded_df.empty:
                st.error("The uploaded CSV is empty.")
            elif uploaded_df["Patient_ID"].isna().any():
                st.error("Patient_ID contains missing values.")
            else:
                uploaded_df["Hour"] = pd.to_numeric(uploaded_df["Hour"], errors="coerce")
                if uploaded_df["Hour"].isna().any():
                    st.error("Hour contains missing or invalid values.")
                elif uploaded_df.duplicated(subset=["Patient_ID", "Hour"]).any():
                    st.error("Duplicate Patient_ID and Hour combinations found. Please correct the CSV.")
                elif st.button("▶ Run Predictions", type="primary", use_container_width=True):
                    with st.spinner("Processing patient records..."):
                        result = prepare_and_predict(uploaded_df)
                        st.session_state.prediction_results = result
                        st.session_state.source_name = uploaded_file.name
                    st.success("Predictions completed. Visit Overview or Patient Explorer for results.")
                    st.rerun()
        except Exception as e:
            st.error(f"CSV processing error: {e}")
    if st.session_state.prediction_results is not None:
        result = st.session_state.prediction_results
        st.markdown("#### Current session results")
        positives = int((result["Prediction"] == "Positive prediction").sum())
        a, b, c = st.columns(3)
        a.metric("Total records", f"{len(result):,}")
        b.metric("Positive", f"{positives:,}")
        c.metric("Negative", f"{len(result)-positives:,}")
        st.dataframe(result[["Patient_ID", "Hour", "Model_Score", "Prediction"]].head(1000), use_container_width=True)
        csv_output = result.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Download Full Prediction Results", csv_output, "SepsisGuard_Predictions.csv", "text/csv", use_container_width=True)

# --------------------------------------------------
# MANUAL ENTRY
# --------------------------------------------------
elif page == "Manual Entry":
    st.markdown('<div class="sg-section">Single Observation Prediction</div>', unsafe_allow_html=True)
    st.caption("Enter available values for one patient observation. Leave unavailable values blank.")
    with st.form("manual_form"):
        patient_id = st.text_input("Patient ID", value="DEMO_001")
        input_values = {}
        groups = {
            "Vitals": ["Temp", "HR", "Resp", "SBP", "DBP", "MAP", "O2Sat"],
            "Blood / Chemistry": ["WBC", "Platelets", "Creatinine", "Glucose", "BUN", "Hgb", "Hct", "HCO3", "Chloride", "Potassium", "Magnesium", "Phosphate", "PaCO2", "BaseExcess", "pH"],
            "Other / Patient Information": ["FiO2", "Unit1", "Hour", "Gender", "Age", "HospAdmTime", "ICULOS"]
        }
        for group_name, features in groups.items():
            st.markdown(f"**{group_name}**")
            cols = st.columns(3)
            for i, feature in enumerate(features):
                with cols[i % 3]:
                    input_values[feature] = st.text_input(feature, placeholder="Optional", key=f"manual_{feature}")
        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)
    if submitted:
        if not patient_id.strip():
            st.error("Please enter a Patient ID.")
        else:
            try:
                row = {"Patient_ID": patient_id.strip()}
                for feature in RAW_FEATURES:
                    val = input_values.get(feature, "").strip()
                    row[feature] = float(val) if val else np.nan
                result = prepare_and_predict(pd.DataFrame([row]))
                score = float(result["Model_Score"].iloc[0])
                pred = result["Prediction"].iloc[0]
                st.markdown("### Result")
                c1, c2 = st.columns(2)
                c1.metric("Model Score", f"{score*100:.2f}%")
                c2.metric("Threshold", "50%")
                if pred == "Positive prediction":
                    st.warning("Positive model prediction: score is at or above the configured 0.50 threshold.")
                else:
                    st.success("Negative model prediction: score is below the configured 0.50 threshold.")
                st.caption("Single-hour demonstration only; it does not reproduce the temporal history used in evaluation.")
            except Exception as e:
                st.error(f"Prediction error: {e}")

# --------------------------------------------------
# PATIENT EXPLORER
# --------------------------------------------------
elif page == "Patient Explorer":
    st.markdown('<div class="sg-section">Patient Explorer</div>', unsafe_allow_html=True)
    result = st.session_state.prediction_results
    if result is None:
        st.info("First run predictions in CSV Monitoring to explore patient records.")
    else:
        patient_ids = sorted(result["Patient_ID"].astype(str).unique().tolist())
        selected_patient = st.selectbox("Select Patient ID", patient_ids)
        patient_data = result[result["Patient_ID"].astype(str) == selected_patient].sort_values("Hour")
        pos = int((patient_data["Prediction"] == "Positive prediction").sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Patient Records", len(patient_data))
        c2.metric("Positive Prediction Hours", pos)
        c3.metric("Highest Model Score", f"{patient_data['Model_Score'].max()*100:.1f}%")
        st.markdown("#### Model score by hour")
        st.line_chart(patient_data.set_index("Hour")["Model_Score"])
        st.markdown("#### Patient prediction history")
        st.dataframe(patient_data[["Patient_ID", "Hour", "Model_Score", "Prediction"]], use_container_width=True)

# --------------------------------------------------
# ABOUT MODEL
# --------------------------------------------------
else:
    st.markdown('<div class="sg-section">About SepsisGuard AI</div>', unsafe_allow_html=True)
    st.markdown("""
    **Purpose:** Academic prototype for exploring model-based sepsis label prediction using patient monitoring data.

    **Model:** Corrected XGBoost model with saved preprocessing pipeline.

    **Inputs:** 29 raw features. Missing values are handled using the saved imputer, and 24 missingness indicators are included, giving 53 processed features.

    **Prediction threshold:** 0.50 (fixed for this prototype).

    **Important limitations:** This application is not clinically validated, does not diagnose sepsis, and must not be used to make real patient-care decisions. Model scores and labels are research outputs and may produce false positives or false negatives.
    """)
    st.markdown("### Evaluated model metrics (test set)")
    metrics = pd.DataFrame({"Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"], "Value": ["87.41%", "9.00%", "52.09%", "15.34%", "0.7949", "0.0994"]})
    st.dataframe(metrics, hide_index=True, use_container_width=True)
    st.warning("The high false-positive rate and low precision mean this prototype is not suitable for clinical use.")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.caption("SepsisGuard AI · Academic Project Prototype · Not for clinical diagnosis or treatment")
