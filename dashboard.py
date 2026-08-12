import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import numpy as np

# 1. Page Configuration
st.set_page_config(page_title="Vantara AI Dashboard", layout="wide")

st.title("📊 Vantara Customer Intelligence Platform")
st.markdown("---")

# 2. Load Data and Identify Features
@st.cache_data
def get_clean_data():
    df = pd.read_csv('data/processed/final_customer_insights.csv')
    # Identify non-feature columns to ignore
    ignore = ['customer id', 'customer_id', 'CustomerID', 'Customer ID', 'segment', 'churn_label', 'churn']
    # Select only numeric features that the model uses
    feature_cols = df.drop(columns=[c for c in ignore if c in df.columns]).select_dtypes(include=[np.number]).columns.tolist()
    return df, feature_cols

try:
    df, feature_cols = get_clean_data()
    st.sidebar.success(f"Successfully loaded {len(feature_cols)} features.")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# 3. Sidebar Navigation
page = st.sidebar.radio("Navigation", ["Business Overview", "AI Churn Predictor"])

if page == "Business Overview":
    st.header("📈 Business Insights")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Customers", len(df))
    c2.metric("Avg Recency", f"{round(df['recency'].mean(), 1)} days")
    c3.metric("Avg Monetary", f"${round(df['monetary'].mean(), 2)}")

    st.subheader("Customer Segment Distribution")
    fig = px.pie(df, names='segment', hole=0.4, color_discrete_sequence=px.colors.sequential.RdBu)
    st.plotly_chart(fig, use_container_width=True)

elif page == "AI Churn Predictor":
    st.header("🔍 Real-time Churn Prediction")
    st.info(f"Note: This model requires inputs for all {len(feature_cols)} features.")

    # 4. Dynamically generate input fields based on dataset features
    st.subheader("Enter Customer Metrics")
    user_inputs = []
    
    # Create inputs in a grid (3 columns)
    cols = st.columns(3)
    for i, col_name in enumerate(feature_cols):
        with cols[i % 3]:
            # Get mean value as a default to make it easy
            default_val = float(df[col_name].mean())
            val = st.number_input(f"{col_name.capitalize()}", value=default_val)
            user_inputs.append(val)

    if st.button("Predict Churn Risk"):
        # The payload now automatically matches the count model expects
        payload = {"features": user_inputs}
        
        try:
            response = requests.post("http://127.0.0.1:8000/predict", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                prob = result['churn_probability']
                
                if result['is_churn']:
                    st.error(f"⚠️ HIGH RISK: {prob*100:.2f}% probability of churning.")
                    st.progress(prob)
                else:
                    st.success(f"✅ LOW RISK: Only {prob*100:.2f}% probability of churning.")
                    st.progress(prob)
            else:
                # This will show you exactly what's wrong if it still fails
                error_msg = response.json().get('detail', 'Unknown Error')
                st.warning(f"API Error: {error_msg}")
                st.write("Ensure your input count matches the model training features.")
                
        except Exception as e:
            st.error("Connection Error: Is your Notebook API cell running?")