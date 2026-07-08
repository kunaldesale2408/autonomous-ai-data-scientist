import os
import time
import json
import httpx
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

# Set page config at the very beginning
st.set_page_config(
    page_title="Autonomous AI Data Scientist Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend REST API configuration
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000/api/v1")

# --- CUSTOM CSS FOR SLEEK DESIGN ---
st.markdown(
    """
    <style>
    /* Gradient headers and glassmorphism styling */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    h1, h2, h3 {
        background: linear-gradient(135deg, #00F2FE 0%, #4FACFE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    div.stButton > button {
        background: linear-gradient(135deg, #00F2FE 0%, #4FACFE 100%);
        color: #0F172A !important;
        font-weight: bold !important;
        border: none !important;
        border-radius: 8px !important;
        transition: all 0.3s ease !important;
        padding: 0.5rem 2rem !important;
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.4);
        color: #0F172A !important;
    }
    .card {
        background-color: #1E293B;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: bold;
        color: #00F2FE;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- SESSION STATE INITIALIZATION ---
if "token" not in st.session_state:
    st.session_state.token = None
if "refresh_token" not in st.session_state:
    st.session_state.refresh_token = None
if "user_email" not in st.session_state:
    st.session_state.user_email = None
if "user_role" not in st.session_state:
    st.session_state.user_role = None
if "active_session_id" not in st.session_state:
    st.session_state.active_session_id = None
if "ingested_dataset_id" not in st.session_state:
    st.session_state.ingested_dataset_id = None
if "schema_definition" not in st.session_state:
    st.session_state.schema_definition = None

# --- HELPER API CALLS ---
def api_request(method: str, path: str, json_data: dict = None, data: dict = None, files: dict = None, params: dict = None):
    """Call Backend REST API managing Bearer tokens automatically."""
    headers = {}
    if st.session_state.token:
        headers["Authorization"] = f"Bearer {st.session_state.token}"
        
    url = f"{BACKEND_URL}{path}"
    try:
        with httpx.Client(timeout=60.0) as client:
            if method.upper() == "GET":
                response = client.get(url, headers=headers, params=params)
            elif method.upper() == "POST":
                response = client.post(url, headers=headers, json=json_data, data=data, files=files, params=params)
            return response
    except Exception as e:
        st.error(f"Failed to connect to the backend server at {url}. Error: {e}")
        return None

# --- AUTHENTICATION PAGES ---
def draw_auth_page():
    st.title("🤖 Autonomous AI Data Scientist Platform")
    st.write("Welcome to the enterprise AutoML and data science platform. Please log in or register to get started.")

    tab1, tab2 = st.tabs(["🔒 Login", "📝 Register"])

    with tab1:
        st.subheader("Login to your account")
        login_email = st.text_input("Email Address", key="login_email")
        login_password = st.text_input("Password", type="password", key="login_password")
        
        if st.button("Log In", key="login_btn"):
            if not login_email or not login_password:
                st.warning("Please fill in both email and password fields.")
                return
                
            res = api_request("POST", "/auth/login", data={"username": login_email, "password": login_password})
            if res and res.status_code == 200:
                data = res.json()
                st.session_state.token = data["access_token"]
                st.session_state.refresh_token = data["refresh_token"]
                st.session_state.user_email = login_email
                
                # Fetch role/profile info
                profile_res = api_request("GET", "/auth/me")
                if profile_res and profile_res.status_code == 200:
                    st.session_state.user_role = profile_res.json()["role"]
                st.success("Successfully logged in!")
                st.rerun()
            else:
                detail = res.json().get("detail", "Invalid email or password.") if res else "Connection Error"
                st.error(f"Login failed: {detail}")

    with tab2:
        st.subheader("Register a new account")
        reg_email = st.text_input("Email Address", key="reg_email")
        reg_password = st.text_input("Password", type="password", key="reg_password")
        reg_role = st.selectbox("Role", ["analyst", "viewer", "admin"], key="reg_role")
        
        if st.button("Register", key="register_btn"):
            if not reg_email or not reg_password:
                st.warning("Please specify email and password details.")
                return
                
            res = api_request("POST", "/auth/register", json_data={"email": reg_email, "password": reg_password, "role": reg_role})
            if res and res.status_code == 201:
                st.success("Account created successfully! Please log in under the Login tab.")
            else:
                detail = res.json().get("detail", "Registration failed.") if res else "Connection Error"
                st.error(f"Registration failed: {detail}")

# --- DASHBOARD PAGES ---

def page_upload():
    st.subheader("📁 Dataset Ingestion & AutoML Initialization")
    
    st.write("Upload any tabular dataset (CSV, Excel, Parquet, or JSON) to infer metadata schema, configure the ML task, and trigger the multi-agent orchestration pipeline.")

    # Show active state
    if st.session_state.active_session_id:
        st.info(f"Active Session ID: `{st.session_state.active_session_id}`")

    uploaded_file = st.file_uploader("Select Tabular File", type=["csv", "xlsx", "parquet", "json"])

    if uploaded_file:
        file_bytes = uploaded_file.read()
        file_name = uploaded_file.name
        
        if st.button("🚀 Upload & Analyze Schema"):
            with st.spinner("Uploading dataset to platform..."):
                res = api_request(
                    "POST",
                    "/datasets/upload",
                    files={"file": (file_name, file_bytes, "application/octet-stream")}
                )
                if res and res.status_code == 201:
                    data = res.json()
                    st.session_state.active_session_id = data["session_id"]
                    st.session_state.ingested_dataset_id = data["dataset_id"]
                    st.success("Dataset uploaded successfully! Triggering schema inference task...")
                    st.rerun()
                else:
                    detail = res.json().get("detail", "Upload failed.") if res else "Connection Error"
                    st.error(f"Ingestion failed: {detail}")

    # Polling progress if session is running schema inference/autoML
    if st.session_state.active_session_id:
        session_id = st.session_state.active_session_id
        
        # Check current status
        res = api_request("GET", f"/datasets/sessions/{session_id}")
        if res and res.status_code == 200:
            sess_info = res.json()
            status = sess_info["status"]
            
            st.markdown(f"**AutoML Pipeline Status:** `{status.upper()}`")
            
            if status == "running" or status == "ingested":
                st.warning("Data scientist agents are actively processing your dataset. Please wait...")
                if st.button("🔄 Refresh Status"):
                    st.rerun()
            elif status == "completed":
                st.success("🎉 Multi-Agent AutoML Orchestration completed successfully!")
                
                # Load metadata
                meta_res = api_request("GET", f"/serving/{session_id}/model-info")
                if meta_res and meta_res.status_code == 200:
                    st.session_state.schema_definition = meta_res.json()
            elif status == "failed":
                st.error("Pipeline run failed. Please check backend logs.")
        else:
            st.warning("Failed to retrieve pipeline run status.")

def page_eda():
    st.subheader("📊 Exploratory Data Analysis & Statistics")
    
    if not st.session_state.active_session_id:
        st.warning("Please upload a dataset on the Upload page first.")
        return

    session_id = st.session_state.active_session_id
    
    # Load dataset schema & metrics from backend
    res = api_request("GET", f"/datasets/sessions/{session_id}")
    if not res or res.status_code != 200:
        st.error("Could not fetch dataset details.")
        return
        
    sess_data = res.json()
    if not sess_data.get("datasets"):
        st.warning("Dataset not uploaded.")
        return
        
    dataset_info = sess_data["datasets"][0]
    schema = dataset_info.get("schema_definition")
    
    if not schema:
        st.warning("AutoML pipeline is still running. Schema reports are not ready yet.")
        return

    st.markdown("### 🗂️ Inferred Dataset Schema")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", schema.get("num_rows", "N/A"))
    with col2:
        st.metric("Total Columns", schema.get("num_cols", "N/A"))
    with col3:
        target_info = schema.get("understanding_report", {}).get("target_column", "Not Set")
        st.metric("Target Variable", target_info)

    # Narrative Summary
    st.markdown("### 📝 Narrative Dataset Summary")
    summary_text = schema.get("understanding_report", {}).get("summary", "No summary generated.")
    st.info(summary_text)

    # Columns details
    st.markdown("### 📋 Columns Data Types & Details")
    col_details = []
    for col_name, info in schema.get("columns", {}).items():
        col_details.append({
            "Column Name": col_name,
            "Type": info.get("dtype"),
            "Inferred Role": info.get("role"),
            "Null Count": info.get("null_count"),
            "Unique Count": info.get("unique_count")
        })
    st.table(pd.DataFrame(col_details))

def page_leaderboard():
    st.subheader("🏆 AutoML Leaderboard & Registered Models")

    if not st.session_state.active_session_id:
        st.warning("Please upload a dataset on the Upload page first.")
        return

    session_id = st.session_state.active_session_id
    
    # Fetch Experiment record from backend
    res = api_request("GET", f"/serving/{session_id}/model-info")
    if res and res.status_code == 200:
        model_info = res.json()
        st.markdown("### 🥇 Champion Model Details")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Model Architecture", model_info["model_name"])
        with col2:
            st.metric("MLflow Run ID", model_info["mlflow_run_id"][:15])
        with col3:
            st.metric("Problem Type", model_info["problem_type"].upper())

        # Show metrics
        st.markdown("### 📈 Evaluation Metrics")
        metrics_df = pd.DataFrame([model_info.get("metrics", {})])
        st.table(metrics_df)

        # Show hyperparameters
        st.markdown("### ⚙️ Tuned Hyperparameters")
        st.json(model_info.get("parameters", {}))
        
        # Download button placeholder/instructions
        st.markdown("### 💾 Export Model")
        st.write("You can download the serialized champion model file (`best_model.joblib`) from your workspace directory under the session files.")
    else:
        st.info("Leaderboard details will be populated once the AutoML pipeline completes.")

def page_predictions():
    st.subheader("🔮 Real-Time Predictions & SHAP Explainability")

    if not st.session_state.active_session_id:
        st.warning("Please upload a dataset on the Upload page first.")
        return

    session_id = st.session_state.active_session_id

    # Retrieve features expected by the model
    info_res = api_request("GET", f"/serving/{session_id}/model-info")
    if not info_res or info_res.status_code != 200:
        st.error("Model artifacts not available. Please verify model training has finished.")
        return
        
    model_info = info_res.json()
    features_list = model_info.get("features", [])
    
    if not features_list:
        st.warning("No input features found for the registered model.")
        return

    st.markdown("### Input Row Features")
    st.write("Specify raw feature values to compute prediction and view local explainability contributions.")
    
    # Generate inputs dynamically
    inputs = {}
    
    # Grid layout for inputs
    cols = st.columns(3)
    for idx, feature in enumerate(features_list):
        col = cols[idx % 3]
        inputs[feature] = col.number_input(f"{feature}", value=0.0, step=1.0)

    explain_flag = st.checkbox("Calculate local SHAP feature contributions", value=True)

    if st.button("🔮 Run Inference"):
        with st.spinner("Executing model prediction..."):
            payload = {
                "session_id": session_id,
                "features": inputs,
                "explain": explain_flag
            }
            res = api_request("POST", "/serving/predict", json_data=payload)
            
            if res and res.status_code == 200:
                result = res.json()
                st.markdown("### 🎯 Inference Results")
                
                prediction_val = result["prediction"]
                st.markdown(f"**Model Prediction:** `{prediction_val}`")
                
                # Draw Plotly SHAP contributions chart
                explanation = result.get("explanation")
                if explain_flag and explanation and "contributions" in explanation:
                    st.markdown("### 📊 Local SHAP Contributions")
                    
                    contributions = explanation["contributions"]
                    base_val = explanation.get("base_value", 0.0)
                    
                    st.write(f"**Base expected output (average value):** `{base_val:.4f}`")
                    
                    # Convert to dataframe for Plotly
                    shap_df = pd.DataFrame([
                        {"Feature": feat, "SHAP Value": val}
                        for feat, val in contributions.items()
                    ]).sort_values(by="SHAP Value", ascending=True)
                    
                    # Assign colors based on positive/negative contributions
                    shap_df["Impact"] = np.where(shap_df["SHAP Value"] >= 0, "Positive", "Negative")
                    
                    fig = px.bar(
                        shap_df,
                        x="SHAP Value",
                        y="Feature",
                        orientation="h",
                        color="Impact",
                        color_discrete_map={"Positive": "#00F2FE", "Negative": "#FF4B4B"},
                        title="Local Feature Contribution Analysis"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                detail = res.json().get("detail", "Prediction failed.") if res else "Connection Error"
                st.error(f"Inference failed: {detail}")

# --- MAIN APP LAYOUT ---
def main():
    if not st.session_state.token:
        draw_auth_page()
    else:
        # Sidebar Navigation
        st.sidebar.title("🤖 AutoML Platform")
        st.sidebar.write(f"Logged in as: `{st.session_state.user_email}`")
        st.sidebar.write(f"Role: `{st.session_state.user_role.upper()}`")
        
        page = st.sidebar.radio(
            "Navigation Menu",
            ["📁 Upload & Ingest", "📊 EDA Reports", "🏆 AutoML Leaderboard", "🔮 Predictions & SHAP"]
        )
        
        if st.sidebar.button("Logout"):
            st.session_state.token = None
            st.session_state.user_email = None
            st.session_state.user_role = None
            st.session_state.active_session_id = None
            st.session_state.schema_definition = None
            st.rerun()

        st.sidebar.markdown("---")
        st.sidebar.caption("Google DeepMind Project Scaffolding. Running on Streamlit 1.30+")

        # Route Pages
        if page == "📁 Upload & Ingest":
            page_upload()
        elif page == "📊 EDA Reports":
            page_eda()
        elif page == "🏆 AutoML Leaderboard":
            page_leaderboard()
        elif page == "🔮 Predictions & SHAP":
            page_predictions()

if __name__ == "__main__":
    main()
