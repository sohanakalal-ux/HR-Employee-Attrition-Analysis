"""
================================================================================
EMPLOYEE ATTRITION INTELLIGENCE DASHBOARD
================================================================================
Author : Sonuuu (Kalal Sohana) | Roll No: 24R11A66H3
Project: Data Analytics Internship - CodTech Technologies
--------------------------------------------------------------------------------
Run with:  streamlit run app.py
================================================================================
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Attrition_clean.csv")
RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "HR_Attrition.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
KPI_PATH = os.path.join(BASE_DIR, "kpi_summary.json")
RESULTS_PATH = os.path.join(BASE_DIR, "model_results.csv")

st.set_page_config(
    page_title="Employee Attrition Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# THEME / CUSTOM CSS  (navy & blue, matches Word report + PPT)
# --------------------------------------------------------------------------
NAVY = "#0B3D6E"
BLUE = "#1F6FB2"
LIGHT_BLUE = "#4F9BD9"
ACCENT = "#C7522A"
BG = "#F4F7FB"

st.markdown(f"""
<style>
    .main {{ background-color: {BG}; }}
    .stApp {{ background-color: {BG}; }}
    h1, h2, h3 {{ color: {NAVY}; font-family: 'Segoe UI', sans-serif; }}
    div[data-testid="stMetric"] {{
        background: white;
        border: 1px solid #e3e9f2;
        border-left: 5px solid {BLUE};
        border-radius: 10px;
        padding: 14px 16px;
        box-shadow: 0 2px 6px rgba(11,61,110,0.06);
    }}
    div[data-testid="stMetricLabel"] {{ color: {NAVY}; font-weight: 600; }}
    .section-header {{
        background: linear-gradient(90deg, {NAVY}, {BLUE});
        color: white;
        padding: 10px 18px;
        border-radius: 8px;
        margin-top: 10px;
        margin-bottom: 14px;
        font-size: 1.05rem;
        font-weight: 600;
    }}
    .risk-high {{ color: white; background: {ACCENT}; padding: 3px 10px; border-radius: 12px; font-weight: 600; }}
    .risk-med  {{ color: white; background: #E0A030; padding: 3px 10px; border-radius: 12px; font-weight: 600; }}
    .risk-low  {{ color: white; background: #2E8B57; padding: 3px 10px; border-radius: 12px; font-weight: 600; }}
    footer {{visibility: hidden;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# DATA / MODEL LOADING
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    if not os.path.exists(DATA_PATH):
        return None
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_kpis():
    if not os.path.exists(KPI_PATH):
        return None
    with open(KPI_PATH) as f:
        return json.load(f)


@st.cache_data
def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    return pd.read_csv(RESULTS_PATH, index_col=0)


@st.cache_resource
def load_model_artifacts():
    try:
        model = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.pkl"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
        return model, scaler, encoders, feature_names
    except FileNotFoundError:
        return None, None, None, None


df = load_data()
kpis = load_kpis()
results_df = load_results()
model, scaler, encoders, feature_names = load_model_artifacts()

# --------------------------------------------------------------------------
# GRACEFUL "NOT TRAINED YET" STATE
# --------------------------------------------------------------------------
if df is None or kpis is None:
    st.title("📊 Employee Attrition Intelligence Dashboard")
    st.error("⚠️ Pipeline outputs not found.")
    st.markdown(f"""
    This dashboard reads data produced by **`attrition_pipeline.py`**, which hasn't
    been run in this environment yet (or its outputs weren't copied here).

    **To fix this, run the following in your project folder:**
    ```bash
    python attrition_pipeline.py
    ```
    This will generate:
    - `data/HR_Attrition_clean.csv`
    - `kpi_summary.json`
    - `model_results.csv`
    - `models/*.pkl`
    - `plots/*.png`

    Then restart the dashboard:
    ```bash
    streamlit run app.py
    ```
    """)
    st.stop()

# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
col_title, col_badge = st.columns([4, 1])
with col_title:
    st.title("📊 Employee Attrition Intelligence Dashboard")
    st.markdown(
        "Data-driven insights into **why employees leave** and **who is at risk next** — "
        "built for HR decision-making."
    )
with col_badge:
    st.markdown(
        f"<div style='text-align:right; padding-top:18px; color:{NAVY}; font-weight:600;'>"
        f"Sonuuu (24R11A66H3)<br><span style='font-size:0.8rem; color:#666;'>CodTech Internship</span></div>",
        unsafe_allow_html=True,
    )

st.markdown("---")

# --------------------------------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------------------------------
st.sidebar.header("🔎 Filters")
departments = ["All"] + sorted(df["Department"].unique().tolist())
sel_dept = st.sidebar.selectbox("Department", departments)

genders = ["All"] + sorted(df["Gender"].unique().tolist())
sel_gender = st.sidebar.selectbox("Gender", genders)

age_min, age_max = int(df["Age"].min()), int(df["Age"].max())
sel_age = st.sidebar.slider("Age Range", age_min, age_max, (age_min, age_max))

filtered = df.copy()
if sel_dept != "All":
    filtered = filtered[filtered["Department"] == sel_dept]
if sel_gender != "All":
    filtered = filtered[filtered["Gender"] == sel_gender]
filtered = filtered[(filtered["Age"] >= sel_age[0]) & (filtered["Age"] <= sel_age[1])]

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Dataset:** IBM HR Analytics Employee Attrition\n\n"
    f"**Records:** {kpis['dataset_records']:,}\n\n"
    f"**Features:** {kpis['dataset_features']}\n\n"
    f"**Best Model:** {kpis['best_model']} (AUC {kpis['best_model_auc']})"
)

# --------------------------------------------------------------------------
# KPI ROW
# --------------------------------------------------------------------------
st.markdown('<div class="section-header">📌 Key HR Metrics (filtered view)</div>', unsafe_allow_html=True)

f_total = len(filtered)
f_attr = (filtered["Attrition"] == "Yes").sum()
f_rate = round((f_attr / f_total) * 100, 2) if f_total else 0
f_income = round(filtered["MonthlyIncome"].mean(), 0) if f_total else 0
f_tenure = round(filtered["YearsAtCompany"].mean(), 1) if f_total else 0
f_satisfaction = round(filtered["JobSatisfaction"].mean(), 2) if f_total else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Employees", f"{f_total:,}")
k2.metric("Attrition Count", f"{f_attr:,}")
k3.metric("Attrition Rate", f"{f_rate}%")
k4.metric("Avg Monthly Income", f"${f_income:,.0f}")
k5.metric("Avg Tenure (yrs)", f"{f_tenure}")
k6.metric("Avg Job Satisfaction", f"{f_satisfaction}/4")

st.caption(
    f"🏢 Highest attrition department overall: **{kpis['highest_attrition_department']}** "
    f"({kpis['highest_attrition_department_rate_pct']}%)  |  "
    f"⏱️ OverTime employees leave at **{kpis['overtime_attrition_rate_pct']}%** vs "
    f"**{kpis['no_overtime_attrition_rate_pct']}%** for non-OverTime staff."
)

st.markdown("---")

# --------------------------------------------------------------------------
# TABS
# --------------------------------------------------------------------------
tab_overview, tab_drivers, tab_model, tab_predict, tab_data = st.tabs(
    ["📈 Attrition Overview", "🧭 Turnover Drivers", "🤖 Model Performance", "🎯 Risk Predictor", "🗂️ Raw Data"]
)

# ---------------- TAB 1: OVERVIEW ----------------
with tab_overview:
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Attrition Split")
        counts = filtered["Attrition"].value_counts().reset_index()
        counts.columns = ["Attrition", "Count"]
        fig = px.pie(counts, names="Attrition", values="Count", hole=0.45,
                     color="Attrition", color_discrete_map={"Yes": ACCENT, "No": NAVY})
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Attrition Rate by Department")
        dept_rate = (filtered.groupby("Department")["Attrition"]
                     .apply(lambda x: (x == "Yes").mean() * 100).reset_index())
        dept_rate.columns = ["Department", "Attrition Rate (%)"]
        fig = px.bar(dept_rate, x="Department", y="Attrition Rate (%)", color="Attrition Rate (%)",
                     color_continuous_scale=["#8FC1E8", NAVY], text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Age Distribution")
        fig = px.histogram(filtered, x="Age", color="Attrition", barmode="overlay",
                            color_discrete_map={"Yes": ACCENT, "No": BLUE}, nbins=20)
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        st.subheader("Monthly Income vs Attrition")
        fig = px.box(filtered, x="Attrition", y="MonthlyIncome", color="Attrition",
                     color_discrete_map={"Yes": ACCENT, "No": BLUE})
        st.plotly_chart(fig, use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        st.subheader("OverTime Impact")
        ot_rate = (filtered.groupby("OverTime")["Attrition"]
                   .apply(lambda x: (x == "Yes").mean() * 100).reset_index())
        ot_rate.columns = ["OverTime", "Attrition Rate (%)"]
        fig = px.bar(ot_rate, x="OverTime", y="Attrition Rate (%)", color="OverTime",
                     color_discrete_map={"Yes": ACCENT, "No": NAVY}, text_auto=".1f")
        st.plotly_chart(fig, use_container_width=True)

    with c6:
        st.subheader("Tenure vs Attrition")
        fig = px.histogram(filtered, x="YearsAtCompany", color="Attrition", barmode="stack",
                            color_discrete_map={"Yes": ACCENT, "No": BLUE}, nbins=15)
        st.plotly_chart(fig, use_container_width=True)

# ---------------- TAB 2: DRIVERS ----------------
with tab_drivers:
    st.subheader("What drives resignation? (Feature Importance — 3 independent methods)")
    st.caption(
        "Three separate techniques were used to cross-validate which factors matter most: "
        "Random Forest importance, XGBoost importance, and model-agnostic Permutation importance."
    )

    method = st.radio("Choose method", ["Random Forest", "XGBoost", "Permutation Importance"], horizontal=True)
    key_map = {
        "Random Forest": "top_5_factors_rf",
        "XGBoost": "top_5_factors_xgb",
        "Permutation Importance": "top_5_factors_permutation",
    }
    img_map = {
        "Random Forest": "11_feature_importance_rf.png",
        "XGBoost": "12_feature_importance_xgb.png",
        "Permutation Importance": "13_feature_importance_permutation.png",
    }
    img_path = os.path.join(BASE_DIR, "plots", img_map[method])
    colL, colR = st.columns([2, 1])
    with colL:
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
    with colR:
        st.markdown(f"**Top 5 factors ({method}):**")
        for i, feat in enumerate(kpis[key_map[method]], 1):
            st.markdown(f"{i}. {feat}")

    st.markdown("---")
    st.subheader("Correlation Heatmap")
    corr_path = os.path.join(BASE_DIR, "plots", "08_correlation_heatmap.png")
    if os.path.exists(corr_path):
        st.image(corr_path, use_container_width=True)

# ---------------- TAB 3: MODEL PERFORMANCE ----------------
with tab_model:
    st.subheader("Classifier Comparison")
    if results_df is not None:
        st.dataframe(
            results_df.style.background_gradient(cmap="Blues", axis=0).format("{:.3f}"),
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        cmp_path = os.path.join(BASE_DIR, "plots", "09_model_comparison.png")
        if os.path.exists(cmp_path):
            st.image(cmp_path, caption="Metric comparison across models", use_container_width=True)
    with c2:
        roc_path = os.path.join(BASE_DIR, "plots", "10_roc_curves.png")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curves", use_container_width=True)

    st.markdown("---")
    st.subheader("Confusion Matrices")
    cm_files = {
        "Logistic Regression": "cm_logistic_regression.png",
        "Random Forest": "cm_random_forest.png",
        "SVM": "cm_svm.png",
        "XGBoost": "cm_xgboost.png",
    }
    cols = st.columns(4)
    for col, (name, fname) in zip(cols, cm_files.items()):
        path = os.path.join(BASE_DIR, "plots", fname)
        if os.path.exists(path):
            col.image(path, caption=name, use_container_width=True)

# ---------------- TAB 4: RISK PREDICTOR ----------------
with tab_predict:
    st.subheader("🎯 Predict Attrition Risk for an Employee")

    if model is None:
        st.warning(
            "Model artifacts not found in `models/`. Run `python attrition_pipeline.py` first "
            "to generate the trained model, then reload this page."
        )
    else:
        st.caption("Enter an employee's profile to estimate resignation risk using the trained XGBoost model.")

        with st.form("predict_form"):
            colA, colB, colC = st.columns(3)
            with colA:
                age = st.slider("Age", 18, 60, 30)
                monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
                years_at_company = st.slider("Years at Company", 0, 40, 3)
                dept = st.selectbox("Department", sorted(df["Department"].unique()))
            with colB:
                overtime = st.selectbox("OverTime", ["Yes", "No"])
                job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
                work_life_balance = st.slider("Work-Life Balance (1-4)", 1, 4, 3)
                job_role = st.selectbox("Job Role", sorted(df["JobRole"].unique()))
            with colC:
                distance = st.slider("Distance From Home (km)", 1, 30, 5)
                num_companies = st.slider("Num Companies Worked", 0, 10, 2)
                total_working_years = st.slider("Total Working Years", 0, 40, 8)
                marital_status = st.selectbox("Marital Status", sorted(df["MaritalStatus"].unique()))

            submitted = st.form_submit_button("🔮 Predict Attrition Risk", use_container_width=True)

        if submitted:
            # Build a full feature row using dataset medians/modes, then override with inputs
            row = {}
            for col in feature_names:
                if df[col].dtype == object:
                    row[col] = df[col].mode()[0]
                else:
                    row[col] = df[col].median()

            overrides = {
                "Age": age, "MonthlyIncome": monthly_income, "YearsAtCompany": years_at_company,
                "Department": dept, "OverTime": overtime, "JobSatisfaction": job_satisfaction,
                "WorkLifeBalance": work_life_balance, "JobRole": job_role,
                "DistanceFromHome": distance, "NumCompaniesWorked": num_companies,
                "TotalWorkingYears": total_working_years, "MaritalStatus": marital_status,
            }
            row.update({k: v for k, v in overrides.items() if k in feature_names})

            input_df = pd.DataFrame([row])[feature_names]
            for col, le in encoders.items():
                if col in input_df.columns:
                    val = input_df[col].iloc[0]
                    if val in le.classes_:
                        input_df[col] = le.transform([val])
                    else:
                        input_df[col] = 0

            scaled = scaler.transform(input_df)
            proba = model.predict_proba(scaled)[0][1]
            risk_pct = round(proba * 100, 1)

            if risk_pct >= 60:
                risk_label, css_class = "HIGH RISK", "risk-high"
            elif risk_pct >= 30:
                risk_label, css_class = "MEDIUM RISK", "risk-med"
            else:
                risk_label, css_class = "LOW RISK", "risk-low"

            st.markdown("### Result")
            r1, r2 = st.columns([1, 2])
            with r1:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": NAVY},
                        "steps": [
                            {"range": [0, 30], "color": "#D9EFD9"},
                            {"range": [30, 60], "color": "#FCE9B8"},
                            {"range": [60, 100], "color": "#F6C7B6"},
                        ],
                    },
                    title={"text": "Attrition Probability"},
                ))
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
            with r2:
                st.markdown(f"<span class='{css_class}'>{risk_label}</span>", unsafe_allow_html=True)
                st.write("")
                st.markdown(
                    f"This employee profile has an estimated **{risk_pct}%** probability of leaving, "
                    f"based on the trained **{kpis['best_model']}**-style ensemble (XGBoost shown here for "
                    f"interactive scoring)."
                )
                tips = []
                if overtime == "Yes":
                    tips.append("Frequent OverTime is a strong churn signal — review workload distribution.")
                if job_satisfaction <= 2:
                    tips.append("Low job satisfaction — consider a 1:1 check-in and role fit review.")
                if work_life_balance <= 2:
                    tips.append("Poor work-life balance — flexible scheduling may help retention.")
                if years_at_company <= 2:
                    tips.append("Early-tenure employees are higher risk — strengthen onboarding & mentoring.")
                if tips:
                    st.markdown("**Suggested HR actions:**")
                    for t in tips:
                        st.markdown(f"- {t}")

# ---------------- TAB 5: RAW DATA ----------------
with tab_data:
    st.subheader("Filtered Employee Records")
    st.dataframe(filtered, use_container_width=True, height=450)
    st.download_button(
        "⬇️ Download filtered data as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_hr_attrition_data.csv",
        mime="text/csv",
    )

st.markdown("---")
st.caption(
    "Employee Attrition Analysis | Data Analytics Internship — CodTech Technologies | "
    "Sonuuu (Kalal Sohana), Roll No. 24R11A66H3 | Dataset: IBM HR Analytics Employee Attrition"
)
