# StayMetrics Pro — Smart Hotel Booking Cancellation Analytics

**Subject:** Applied Data Analytics (ADA) — M.Sc. Computer Science Mini Project  
**Application Name:** StayMetrics Pro  

---

## 1. Overview

**StayMetrics Pro** is an interactive hotel booking cancellation analytics and risk prediction application built with Python, Streamlit, Pandas, Plotly, and Scikit-learn. It automatically loads the local Hotel Booking Demand dataset (`data/hotels.csv`) on startup and provides executive metrics, exploratory breakdowns, Logistic Regression prediction with a risk gauge, model evaluation, and dataset inspection.

---

## 2. Project Structure

```text
staymetrics_pro/
├── .streamlit/
│   └── config.toml        # Base dark theme & offline configuration
├── assets/
│   └── style.css          # Dark navy and teal dashboard styling
├── data/
│   └── hotels.csv         # Local Hotel Booking Demand dataset
├── app.py                 # Main Streamlit app and 5-page navigation
├── analytics.py           # KPIs, trends, correlation, and filtered analytics
├── prediction.py          # Logistic Regression pipeline, metrics, and risk scoring
├── utils.py               # Automatic local CSV loading, cleaning, and UI helpers
├── requirements.txt       # Required Python libraries
└── README.md              # Project documentation and run instructions
```

---

## 3. Application Pages

1. **Dashboard**: Four KPI cards (`Total Bookings`, `Cancelled Bookings`, `Non-Cancelled Bookings`, `Cancellation Rate`), booking status donut chart, monthly booking volume and cancellation rate combo chart, City Hotel vs Resort Hotel comparison, and 3 dynamic business insights.
2. **Booking Analytics**: Hotel Type and Arrival Month filters with four charts (`Hotel Type`, `Deposit Type`, `Lead Time`, and `Average Daily Rate in €`) plus dynamic data-driven interpretations.
3. **Cancellation Prediction**: Two-column booking form (`Hotel Type`, `Lead Time`, `Adults`, `Total Stay Duration`, `Deposit Type`, `Previous Cancellations`, `Average Daily Rate in €`) with a full-width **Analyze Cancellation Risk** button, semicircular Plotly risk gauge, risk tier (`Low` < 35%, `Medium` 35%–64.9%, `High` >= 65%), and feature-based explanation.
4. **Model Performance**: Held-out 20% test evaluation cards (`Accuracy`, `Precision`, `Recall`, `F1 Score`, `ROC-AUC`), training/testing split sizes, Confusion Matrix heatmap, ROC Curve, and evaluation summary.
5. **Data Explorer**: Dataset quality KPIs (`Total Records`, `Total Columns`, `Missing Values`, `Duplicate Records`), Hotel Type & Booking Status filters, dataset preview, descriptive statistics, numerical correlation heatmap, and data preprocessing summary.

---

## 4. Setup & Execution

1. Ensure the original Hotel Booking Demand CSV file is located at `data/hotels.csv` relative to the project root.
2. Open a terminal in `staymetrics_pro`:
   ```bash
   cd staymetrics_pro
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the application:
   ```bash
   streamlit run app.py
   ```
5. Open the local URL printed in the terminal (for example, `http://localhost:8501`).

---

## Project Objectives

- Analyze hotel booking and cancellation patterns.
- Identify factors affecting booking cancellations.
- Understand customer booking behavior.
- Visualize important hotel booking statistics.
- Support data-driven decision-making.

---

## Learning Outcomes

- Understanding data cleaning and preprocessing techniques.
- Performing Exploratory Data Analysis (EDA).
- Analyzing hotel booking and cancellation trends.
- Identifying factors influencing customer booking behavior.
- Creating meaningful data visualizations.
- Developing an analytics dashboard using Python and Streamlit.
- Improving analytical and problem-solving skills.
