import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import numpy as np

# 1. Page Configuration
st.set_page_config(
    page_title="Vantara Customer Intelligence",
    page_icon="🛡️",
    layout="wide"
)
# 2. Updated CSS for Dark Mode visibility
st.markdown("""
    <style>
    /* Metric Cards Fix */
    [data-testid="stMetric"] {
        background-color: #262730; /* Darker background */
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #464855;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    /* Metric Label (Heading) color */
    [data-testid="stMetricLabel"] > div {
        color: #9ea4b0 !important;
    }
    /* Metric Value (Number) color */
    [data-testid="stMetricValue"] > div {
        color: #ffffff !important;
        font-weight: bold;
    }
    .stButton>button { 
        width: 100%; 
        border-radius: 5px; 
        height: 3em; 
        background-color: #004aad; 
        color: white; 
    }
    </style>
    """, unsafe_allow_html=True)


# 3. Data Loading & Cleaning
@st.cache_data
def load_and_prep_data():
    df = pd.read_csv('data/processed/final_customer_insights.csv')
    
    # Map numeric segments to business names
    segment_map = {0: 'At-Risk', 1: 'Loyal', 2: 'VIP', 3: 'Potential/New'}
    if 'segment' in df.columns:
        df['segment_name'] = df['segment'].map(segment_map).fillna('Other')
    else:
        df['segment_name'] = 'General'
        
    # Find the correct Customer ID column dynamically
    possible_id_cols = ['customer_id', 'Customer ID', 'CustomerID', 'customer id']
    actual_id_col = next((col for col in possible_id_cols if col in df.columns), 'ID')
    
    # Identify numeric features for AI model
    ignore = [actual_id_col, 'segment', 'churn_label', 'churn', 'segment_name']
    feature_cols = df.drop(columns=[c for c in ignore if c in df.columns]).select_dtypes(include=[np.number]).columns.tolist()
    
    return df, feature_cols, actual_id_col

try:
    df, feature_cols, id_col = load_and_prep_data()
except Exception as e:
    st.error(f"Data Error: {e}")
    st.stop()

# 4. Sidebar Branding
with st.sidebar:
    st.title("🛡️ Vantara AI")
    st.write("Retail Intelligence Suite")
    st.markdown("---")
    page = st.radio("Navigation", ["Business Overview", "Predictive Analytics (AI)"])
    st.markdown("---")
    st.success(f"System Ready: {len(feature_cols)} Features")
    st.info("Author: Rohan Suresh Bramhankar")

# 5. PAGE 1: Business Overview
if page == "Business Overview":
    st.title("📊 Strategic Business Insights")
    
    # Row 1: KPI Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Customers", f"{len(df):,}")
    m2.metric("Total Revenue", f"${df['monetary'].sum():,.0f}")
    m3.metric("Avg Spend", f"${df['monetary'].mean():,.2f}")
    m4.metric("At-Risk Count", f"{len(df[df['segment_name']=='At-Risk']):,}")

    st.markdown("---")

    # Row 2: Visualizations
    c1, c2 = st.columns(2)
    
    with c1:
        st.subheader("Customer Segment Mix")
        fig_pie = px.pie(df, names='segment_name', hole=0.4, 
                         color_discrete_sequence=px.colors.sequential.RdBu)
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        st.subheader("Revenue vs Frequency (Engagement)")
        # FIX: Clip negative monetary values for bubble size only
        df_plot = df.copy()
        df_plot['size_metric'] = df_plot['monetary'].clip(lower=0)
        
        fig_scatter = px.scatter(df_plot, x='frequency', y='monetary', color='segment_name',
                                 size='size_metric', hover_data=['recency', 'monetary'],
                                 template="plotly_white")
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")
    
    # Row 3: Top Customers Table
    st.subheader("Top 10 High-Value Customers (VIP)")
    top_10 = df.nlargest(10, 'monetary')[[id_col, 'monetary', 'frequency', 'segment_name']]
    top_10 = top_10.rename(columns={id_col: "Customer ID"})
    st.table(top_10.style.format({"monetary": "${:,.2f}"}))

# 6. PAGE 2: Predictive Analytics (AI)
elif page == "Predictive Analytics (AI)":
    st.title("🔍 Real-time Churn Risk Assessment")
    st.write("Using Deep Learning (ANN) to predict customer flight risk.")
    
    # Dynamic Input Form
    with st.container():
        st.subheader("Enter Behavioral Metrics")
        cols = st.columns(3)
        user_inputs = []
        
        for i, feature in enumerate(feature_cols):
            with cols[i % 3]:
                # Use mean as default
                default_val = float(df[feature].mean())
                val = st.number_input(f"{feature.replace('_', ' ').title()}", value=default_val)
                user_inputs.append(val)

    st.markdown("---")

    if st.button("Run AI Prediction"):
        with st.spinner('Contacting Vantara API...'):
            try:
                # Call FastAPI
                response = requests.post("http://127.0.0.1:8000/predict", json={"features": user_inputs})
                
                if response.status_code == 200:
                    result = response.json()
                    prob = result['churn_probability']
                    
                    st.subheader("Prediction Result")
                    if result['is_churn']:
                        st.error(f"### HIGH RISK PROFILE ({prob*100:.1f}%)")
                        st.markdown("**Recommendation:** Issue loyalty discount & contact via customer success.")
                    else:
                        st.success(f"### STABLE PROFILE ({prob*100:.1f}%)")
                        st.markdown("**Recommendation:** Include in standard upsell marketing campaigns.")
                    st.progress(prob)
                else:
                    st.warning(f"API Error: {response.json().get('detail')}")
            except:
                st.error("Connection Failed: Ensure your Notebook API cell is running.")

# 7. Footer
st.markdown("---")
st.caption("Vantara Retail Intelligence Platform © 2026")