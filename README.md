# 📊 Vantara Customer Intelligence Platform
**An AI-Powered Analytics Solution for Churn Prediction & Customer Lifetime Value (CLV)**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.95%2B-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.22%2B-red.svg)](https://streamlit.io/)

---

## 📝 Project Overview
Vantara is a comprehensive customer intelligence platform developed to help retail businesses reduce churn and optimize customer retention. By leveraging **Deep Learning (ANN)** and **Explainable AI (SHAP)**, the platform identifies high-risk customers and provides actionable insights for personalized marketing campaigns.

## 🚀 Key Features
- **Predictive Churn Modeling:** High-accuracy ANN model to identify at-risk customers.
- **Behavioral Segmentation:** RFM-based clustering to categorize customers into VIP, Loyal, and At-Risk groups.
- **Explainable AI (XAI):** Integration of **SHAP** to interpret model decisions and identify global churn drivers.
- **Sequential Analysis:** **LSTM** modeling to predict future purchase timing.
- **Anomaly Detection:** **Autoencoders** to identify suspicious transaction patterns.
- **Real-time API:** **FastAPI** backend providing sub-400ms inference.
- **Interactive Dashboard:** **Streamlit** frontend for business stakeholders to visualize metrics and predict risks.

## 📂 Repository Structure
```text
Vantara_Project/
├── data/
│   ├── raw/                # Original transaction logs (Excel/CSV)
│   ├── processed/          # Cleaned & Feature-engineered datasets
├── models/                 # Saved ANN (.h5), Scalers (.pkl), & Clusters
├── notebooks/              # Jupyter Notebooks for EDA, Training, & XAI
├── src/                    # Python utility scripts
├── app.py                  # FastAPI Backend Implementation
├── dashboard.py            # Streamlit Dashboard Frontend
├── Dockerfile              # Containerization Configuration
├── requirements.txt        # Python Dependencies
└── README.md               # Project Documentation




🛠️ Tech Stack
Deep Learning: TensorFlow, Keras (ANN, LSTM, Autoencoder)
Interpretability: SHAP, LIME
API Development: FastAPI, Uvicorn
Frontend Dashboard: Streamlit, Plotly
Data Engineering: Pandas, Scikit-Learn, NumPy
Deployment: Docker
🔧 Installation & Setup
1.Clone the Repository:
git clone https://github.com/your-username/Vantara_Project.git
cd Vantara_Project

2.Setup Virtual Environment:
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

3.Install Dependencies:
pip install -r requirements.txt

🎮 Running the Platform
1.Start the Backend API:
Run the last cell in the notebooks/03_Deep_Learning_XAI.ipynb file to start the FastAPI server. Alternatively, run:
python app.py

2.Start the Dashboard
Open a new terminal and run:
streamlit run dashboard.py

📈 Model Insights
Top Churn Drivers: Recency (days since last purchase) and Frequency were identified as the strongest predictors.
Retention Strategy: The dashboard provides specific recommendations (e.g., "High Risk - Send 20% Discount") based on AI risk probabilities.
👤 Author
Rohan Suresh Bramhankar
Customer Intelligence Intern @ Internmo