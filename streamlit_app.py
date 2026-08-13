"""
HR Attrition Analytics Dashboard
==================================
Interactive Streamlit dashboard for HR stakeholders:
 - Top-line KPI cards
 - Attrition breakdowns by department, overtime, job satisfaction, age
 - Model performance comparison
 - Live "what-if" attrition risk predictor for a single employee

Run:  streamlit run streamlit_app.py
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
DATA_PATH = os.path.join(BASE_DIR, "data", "hr_attrition_clean.csv")
KPI_PATH = os.path.join(BASE_DIR, "hr_kpis.json")
RESULTS_PATH = os.path.join(BASE_DIR, "model_comparison_results.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

st.set_page_config(page_title="HR Attrition Analytics", layout="wide", page_icon="📊")

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
.kpi-card {
    background-color: #0f2c4c;
    padding: 18px 16px;
    border-radius: 10px;
    text-align: center;
    color: white;
}
.kpi-value { font-size: 28px; font-weight: 700; margin: 0; }
.kpi-label { font-size: 13px; opacity: 0.85; margin: 0; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading (cached, graceful failure if pipeline hasn't been run yet)
# ---------------------------------------------------------------------------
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
        model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
        scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
        feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
        with open(os.path.join(MODELS_DIR, "best_model_name.txt")) as f:
            model_name = f.read().strip()
        return model, scaler, feature_names, model_name
    except FileNotFoundError:
        return None, None, None, None


df = load_data()
kpis = load_kpis()
results_df = load_results()
model, scaler, feature_names, model_name = load_model_artifacts()

st.title("📊 HR Attrition Analytics Dashboard")
st.caption("Employee turnover analysis & prediction — IBM HR Analytics dataset (1,470 employees)")

if df is None or kpis is None:
    st.error(
        "⚠️ Pipeline output not found.\n\n"
        "This dashboard reads files produced by `attrition_pipeline.py` "
        "(`data/hr_attrition_clean.csv`, `hr_kpis.json`, and the `models/` folder).\n\n"
        "**To fix:** run the pipeline first from the project folder:\n"
        "```\npython attrition_pipeline.py\n```\n"
        "then relaunch this dashboard with `streamlit run streamlit_app.py`."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_deepdive, tab_models, tab_predict = st.tabs(
    ["🏠 KPI Overview", "🔍 Deep Dive", "🤖 Model Performance", "🎯 Attrition Risk Predictor"]
)

# ===========================================================================
# TAB 1: KPI OVERVIEW
# ===========================================================================
with tab_overview:
    col1, col2, col3, col4, col5 = st.columns(5)
    kpi_cols = [
        (col1, f"{kpis['total_employees']:,}", "Total Employees"),
        (col2, f"{kpis['attrition_rate_pct']}%", "Attrition Rate"),
        (col3, f"{kpis['avg_age']}", "Avg. Age"),
        (col4, f"${kpis['avg_monthly_income']:,.0f}", "Avg. Monthly Income"),
        (col5, f"{kpis['avg_years_at_company']}", "Avg. Years at Company"),
    ]
    for col, value, label in kpi_cols:
        with col:
            st.markdown(
                f'<div class="kpi-card"><p class="kpi-value">{value}</p>'
                f'<p class="kpi-label">{label}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("###")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Attrition by Department")
        dept_data = pd.Series(kpis["attrition_by_department"]).sort_values(ascending=False)
        fig = px.bar(
            x=dept_data.index, y=dept_data.values,
            labels={"x": "Department", "y": "Attrition Rate (%)"},
            color=dept_data.values, color_continuous_scale="Reds",
        )
        fig.update_layout(coloraxis_showscale=False, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Overtime Impact on Attrition")
        ot_data = pd.DataFrame({
            "Group": ["Works Overtime", "No Overtime"],
            "Attrition Rate (%)": [kpis["overtime_attrition_rate_pct"], kpis["no_overtime_attrition_rate_pct"]],
        })
        fig = px.bar(ot_data, x="Group", y="Attrition Rate (%)", color="Group",
                     color_discrete_map={"Works Overtime": "#c0392b", "No Overtime": "#1f4e79"})
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        f"💡 **Key insight:** Employees working overtime leave at "
        f"**{kpis['overtime_attrition_rate_pct']}%** vs **{kpis['no_overtime_attrition_rate_pct']}%** "
        f"for those who don't — nearly 3x higher. Top predictive factors: "
        f"{', '.join(kpis['top_5_features'])}."
    )

# ===========================================================================
# TAB 2: DEEP DIVE
# ===========================================================================
with tab_deepdive:
    st.subheader("Filter the workforce")
    f1, f2, f3 = st.columns(3)
    with f1:
        departments = st.multiselect("Department", sorted(df["Department"].unique()),
                                      default=sorted(df["Department"].unique()))
    with f2:
        age_range = st.slider("Age range", int(df["Age"].min()), int(df["Age"].max()),
                               (int(df["Age"].min()), int(df["Age"].max())))
    with f3:
        overtime_filter = st.multiselect("OverTime", sorted(df["OverTime"].unique()),
                                          default=sorted(df["OverTime"].unique()))

    filtered = df[
        df["Department"].isin(departments)
        & df["Age"].between(*age_range)
        & df["OverTime"].isin(overtime_filter)
    ]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} employees")

    d1, d2 = st.columns(2)
    with d1:
        st.subheader("Age Distribution by Attrition")
        fig = px.histogram(filtered, x="Age", color="Attrition", barmode="overlay",
                            color_discrete_map={"Yes": "#c0392b", "No": "#1f4e79"}, opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)

    with d2:
        st.subheader("Monthly Income by Attrition")
        fig = px.box(filtered, x="Attrition", y="MonthlyIncome", color="Attrition",
                      color_discrete_map={"Yes": "#c0392b", "No": "#1f4e79"})
        st.plotly_chart(fig, use_container_width=True)

    d3, d4 = st.columns(2)
    with d3:
        st.subheader("Attrition by Job Satisfaction")
        js = pd.crosstab(filtered["JobSatisfaction"], filtered["Attrition"], normalize="index")["Yes"] * 100
        fig = px.bar(x=js.index.astype(str), y=js.values,
                     labels={"x": "Job Satisfaction (1=Low, 4=Very High)", "y": "Attrition Rate (%)"},
                     color=js.values, color_continuous_scale="Reds")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with d4:
        st.subheader("Attrition by Job Role")
        role = pd.crosstab(filtered["JobRole"], filtered["Attrition"], normalize="index")["Yes"].sort_values(ascending=False) * 100
        fig = px.bar(x=role.values, y=role.index, orientation="h",
                     labels={"x": "Attrition Rate (%)", "y": "Job Role"},
                     color=role.values, color_continuous_scale="Reds")
        fig.update_layout(coloraxis_showscale=False, height=420)
        st.plotly_chart(fig, use_container_width=True)

    with st.expander("View filtered raw data"):
        st.dataframe(filtered, use_container_width=True)

# ===========================================================================
# TAB 3: MODEL PERFORMANCE
# ===========================================================================
with tab_models:
    st.subheader("Classifier Comparison")
    if results_df is not None:
        st.dataframe(
            results_df.style.format("{:.4f}").highlight_max(axis=0, color="#d4edda"),
            use_container_width=True,
        )
        fig = go.Figure()
        for metric in results_df.columns:
            fig.add_trace(go.Bar(name=metric, x=results_df.index, y=results_df[metric]))
        fig.update_layout(barmode="group", title="Metric Comparison Across Models",
                           yaxis_title="Score")
        st.plotly_chart(fig, use_container_width=True)

        st.success(
            f"🏆 **Best model: {kpis['best_model']}** — "
            f"ROC-AUC {kpis['best_model_roc_auc']}, "
            f"Accuracy {kpis['best_model_accuracy']}, "
            f"F1-Score {kpis['best_model_f1']}"
        )
    else:
        st.warning("Model comparison results not found. Run the pipeline first.")

    st.subheader("Top Predictive Factors")
    fi_path = os.path.join(BASE_DIR, "feature_importance_summary.csv")
    if os.path.exists(fi_path):
        fi_df = pd.read_csv(fi_path, index_col=0)
        top15 = fi_df["RandomForest"].sort_values(ascending=False).head(15)
        fig = px.bar(x=top15.values, y=top15.index, orientation="h",
                     labels={"x": "Importance", "y": "Feature"},
                     color=top15.values, color_continuous_scale="Blues")
        fig.update_layout(coloraxis_showscale=False, yaxis={"categoryorder": "total ascending"}, height=500)
        st.plotly_chart(fig, use_container_width=True)

# ===========================================================================
# TAB 4: ATTRITION RISK PREDICTOR
# ===========================================================================
with tab_predict:
    st.subheader("Predict attrition risk for an individual employee")

    if model is None:
        st.warning("Trained model not found. Run `attrition_pipeline.py` first to generate `models/best_model.pkl`.")
    else:
        st.caption(f"Using best model: **{model_name}**")
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.slider("Age", 18, 60, 35)
            monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=100)
            total_working_years = st.slider("Total Working Years", 0, 40, 8)
            years_at_company = st.slider("Years at Company", 0, 40, 5)
        with p2:
            department = st.selectbox("Department", sorted(df["Department"].unique()))
            job_role = st.selectbox("Job Role", sorted(df["JobRole"].unique()))
            overtime = st.selectbox("OverTime", ["Yes", "No"])
            distance_from_home = st.slider("Distance From Home (miles)", 1, 30, 8)
        with p3:
            job_satisfaction = st.select_slider("Job Satisfaction", [1, 2, 3, 4], value=3)
            work_life_balance = st.select_slider("Work-Life Balance", [1, 2, 3, 4], value=3)
            marital_status = st.selectbox("Marital Status", sorted(df["MaritalStatus"].unique()))
            num_companies_worked = st.slider("Number of Companies Worked", 0, 10, 2)

        if st.button("Predict Attrition Risk", type="primary"):
            # Build a template row from the median/mode of the training data, then override
            template = df.drop(columns=["Attrition"]).iloc[0:1].copy()
            for col in template.columns:
                if df[col].dtype == object:
                    template[col] = df[col].mode()[0]
                else:
                    template[col] = df[col].median()

            overrides = {
                "Age": age, "MonthlyIncome": monthly_income,
                "TotalWorkingYears": total_working_years, "YearsAtCompany": years_at_company,
                "Department": department, "JobRole": job_role, "OverTime": overtime,
                "DistanceFromHome": distance_from_home, "JobSatisfaction": job_satisfaction,
                "WorkLifeBalance": work_life_balance, "MaritalStatus": marital_status,
                "NumCompaniesWorked": num_companies_worked,
            }
            for k, v in overrides.items():
                if k in template.columns:
                    template[k] = v

            # Encode the same way the pipeline did
            input_df = template.copy()
            from sklearn.preprocessing import LabelEncoder
            for col in ["OverTime", "Gender"]:
                if col in input_df.columns:
                    le = LabelEncoder()
                    le.fit(df[col])
                    input_df[col] = le.transform(input_df[col])

            cat_cols = [c for c in input_df.select_dtypes(include="object").columns]
            input_encoded = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)
            input_encoded = input_encoded.reindex(columns=feature_names, fill_value=0)

            input_scaled = scaler.transform(input_encoded)
            proba = model.predict_proba(input_scaled)[0][1]
            pred = model.predict(input_scaled)[0]

            risk_pct = proba * 100
            if risk_pct >= 60:
                risk_label, color = "High Risk", "#c0392b"
            elif risk_pct >= 30:
                risk_label, color = "Moderate Risk", "#e67e22"
            else:
                risk_label, color = "Low Risk", "#1f8a4c"

            r1, r2 = st.columns([1, 2])
            with r1:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=risk_pct,
                    title={"text": risk_label},
                    gauge={"axis": {"range": [0, 100]},
                           "bar": {"color": color},
                           "steps": [
                               {"range": [0, 30], "color": "#d4edda"},
                               {"range": [30, 60], "color": "#fff3cd"},
                               {"range": [60, 100], "color": "#f8d7da"},
                           ]},
                    number={"suffix": "%"},
                ))
                fig.update_layout(height=300, margin=dict(t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
            with r2:
                st.markdown(f"### {'⚠️ Likely to leave' if pred == 1 else '✅ Likely to stay'}")
                st.write(f"Predicted attrition probability: **{risk_pct:.1f}%**")
                if overtime == "Yes":
                    st.write("- Working overtime is strongly associated with higher attrition risk in this dataset.")
                if job_satisfaction <= 2:
                    st.write("- Low job satisfaction is a recurring factor in employees who leave.")
                if work_life_balance <= 2:
                    st.write("- Poor work-life balance correlates with higher turnover.")
                if years_at_company <= 2:
                    st.write("- Newer employees (≤2 years tenure) show elevated attrition rates in this dataset.")

st.markdown("---")
st.caption(
    "Data source: IBM HR Analytics Employee Attrition & Performance dataset (Kaggle/UCI-style public HR dataset). "
    "Built for internship deliverable — Employee Attrition Analysis."
)
