"""
Employee Attrition Analysis & Prediction Pipeline
===================================================
Goal: Understand and predict employee turnover using HR analytics data.

Dataset : IBM HR Analytics Employee Attrition & Performance
Source  : Kaggle (https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
Records : 1,470 employees, 35 attributes (fictional dataset created by IBM data scientists)
Target  : Attrition (Yes/No)

Pipeline stages:
 1. Data loading & cleaning
 2. Exploratory Data Analysis (EDA) with saved plots
 3. Feature engineering (encoding categorical variables, scaling)
 4. Model training: Logistic Regression, Random Forest, SVM, XGBoost
 5. Evaluation: Accuracy, Precision, Recall, F1, ROC-AUC
 6. Feature importance via 3 methods (model-based, permutation, coefficients)
 7. HR KPI summary export (used by the Streamlit dashboard)

Run:  python attrition_pipeline.py
"""

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import xgboost as xgb
import joblib

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "hr_attrition.csv")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
print("=" * 70)
print("STEP 1: Loading Data")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(f"Attrition rate: {(df['Attrition'] == 'Yes').mean() * 100:.2f}%")

# ---------------------------------------------------------------------------
# 2. DATA CLEANING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 2: Data Cleaning")
print("=" * 70)

print("Missing values:", df.isnull().sum().sum(), "total missing cells")

# Columns that are constant across all rows carry no predictive signal
constant_cols = [c for c in df.columns if df[c].nunique() == 1]
print(f"Dropping constant columns (no variance): {constant_cols}")
df.drop(columns=constant_cols, inplace=True)

# EmployeeNumber is a unique identifier, not a feature
if "EmployeeNumber" in df.columns:
    df.drop(columns=["EmployeeNumber"], inplace=True)

df.drop_duplicates(inplace=True)
print(f"Shape after cleaning: {df.shape}")

df_clean = df.copy()
df_clean.to_csv(os.path.join(BASE_DIR, "data", "hr_attrition_clean.csv"), index=False)

# ---------------------------------------------------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 3: Exploratory Data Analysis")
print("=" * 70)

target_col = "Attrition"
df_eda = df_clean.copy()
df_eda["AttritionFlag"] = (df_eda[target_col] == "Yes").astype(int)

# --- Plot 1: Attrition class balance ---
plt.figure(figsize=(5, 4))
counts = df_eda[target_col].value_counts()
colors = ["#1f4e79", "#c0392b"]
plt.bar(counts.index, counts.values, color=colors)
for i, v in enumerate(counts.values):
    plt.text(i, v + 10, str(v), ha="center", fontweight="bold")
plt.title("Attrition Class Distribution")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_attrition_distribution.png"))
plt.close()

# --- Plot 2: Attrition by Department ---
plt.figure(figsize=(6, 4))
dept_attr = pd.crosstab(df_eda["Department"], df_eda[target_col], normalize="index") * 100
dept_attr["Yes"].sort_values(ascending=False).plot(kind="bar", color="#c0392b")
plt.title("Attrition Rate (%) by Department")
plt.ylabel("Attrition Rate (%)")
plt.xlabel("Department")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_attrition_by_department.png"))
plt.close()

# --- Plot 3: Age distribution by attrition ---
plt.figure(figsize=(6, 4))
sns.kdeplot(data=df_eda, x="Age", hue=target_col, fill=True,
            palette={"Yes": "#c0392b", "No": "#1f4e79"}, common_norm=False)
plt.title("Age Distribution by Attrition Status")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_age_distribution.png"))
plt.close()

# --- Plot 4: Monthly income by attrition ---
plt.figure(figsize=(6, 4))
sns.boxplot(data=df_eda, x=target_col, y="MonthlyIncome", palette=["#1f4e79", "#c0392b"])
plt.title("Monthly Income by Attrition Status")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "04_income_by_attrition.png"))
plt.close()

# --- Plot 5: Attrition by OverTime ---
plt.figure(figsize=(5, 4))
ot_attr = pd.crosstab(df_eda["OverTime"], df_eda[target_col], normalize="index") * 100
ot_attr["Yes"].plot(kind="bar", color="#c0392b")
plt.title("Attrition Rate (%) by OverTime Status")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "05_attrition_by_overtime.png"))
plt.close()

# --- Plot 6: Correlation heatmap (numeric features) ---
plt.figure(figsize=(12, 9))
numeric_df = df_eda.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, cmap="RdBu_r", center=0, linewidths=0.4, cbar_kws={"shrink": 0.7})
plt.title("Correlation Heatmap - Numeric Features")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_correlation_heatmap.png"))
plt.close()

# --- Plot 7: Job satisfaction vs attrition ---
plt.figure(figsize=(5, 4))
js_attr = pd.crosstab(df_eda["JobSatisfaction"], df_eda[target_col], normalize="index") * 100
js_attr["Yes"].plot(kind="bar", color="#c0392b")
plt.title("Attrition Rate (%) by Job Satisfaction Level")
plt.xlabel("Job Satisfaction (1=Low, 4=Very High)")
plt.ylabel("Attrition Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "07_jobsatisfaction_attrition.png"))
plt.close()

print(f"Saved 7 EDA plots to {PLOTS_DIR}")

# ---------------------------------------------------------------------------
# 4. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 4: Feature Engineering")
print("=" * 70)

df_model = df_clean.copy()
df_model["Attrition"] = df_model["Attrition"].map({"Yes": 1, "No": 0})

binary_cols = []
for col in ["OverTime", "Gender"]:
    if col in df_model.columns:
        le = LabelEncoder()
        df_model[col] = le.fit_transform(df_model[col])
        binary_cols.append(col)

categorical_cols = [c for c in df_model.select_dtypes(include="object").columns]
print(f"One-hot encoding categorical columns: {categorical_cols}")
df_model = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

X = df_model.drop(columns=["Attrition"])
y = df_model["Attrition"]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.pkl"))

# ---------------------------------------------------------------------------
# 5. MODEL TRAINING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 5: Model Training")
print("=" * 70)

# Attrition is imbalanced (~16% Yes) -> use class_weight / scale_pos_weight
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE),
    "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, eval_metric="logloss",
        random_state=RANDOM_STATE
    ),
}

results = {}
trained_models = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    results[name] = metrics
    trained_models[name] = model

    print(f"  Accuracy : {metrics['Accuracy']:.4f}")
    print(f"  Precision: {metrics['Precision']:.4f}")
    print(f"  Recall   : {metrics['Recall']:.4f}")
    print(f"  F1-Score : {metrics['F1-Score']:.4f}")
    print(f"  ROC-AUC  : {metrics['ROC-AUC']:.4f}")

    joblib.dump(model, os.path.join(MODELS_DIR, f"{name.replace(' ', '_').lower()}.pkl"))

results_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
results_df.to_csv(os.path.join(BASE_DIR, "model_comparison_results.csv"))
print("\nModel comparison (sorted by ROC-AUC):")
print(results_df.round(4))

best_model_name = results_df.index[0]
best_model = trained_models[best_model_name]
joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
with open(os.path.join(MODELS_DIR, "best_model_name.txt"), "w") as f:
    f.write(best_model_name)
print(f"\nBest model by ROC-AUC: {best_model_name}")

# ---------------------------------------------------------------------------
# 6. EVALUATION PLOTS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 6: Evaluation Plots")
print("=" * 70)

# --- Metrics comparison bar chart ---
plt.figure(figsize=(9, 5))
results_df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
    kind="bar", figsize=(9, 5), colormap="RdBu"
)
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "08_model_comparison.png"))
plt.close()

# --- ROC curves ---
plt.figure(figsize=(6, 5))
for name, model in trained_models.items():
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = results[name]["ROC-AUC"]
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - All Models")
plt.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "09_roc_curves.png"))
plt.close()

# --- Confusion matrix for best model ---
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Attrition", "Attrition"],
            yticklabels=["No Attrition", "Attrition"])
plt.title(f"Confusion Matrix - {best_model_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "10_confusion_matrix.png"))
plt.close()

# ---------------------------------------------------------------------------
# 7. FEATURE IMPORTANCE (3 methods)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 7: Feature Importance Analysis")
print("=" * 70)

# Method 1: Model-based importance (Random Forest native importance)
tree_model = trained_models["Random Forest"]
importance_rf = pd.Series(tree_model.feature_importances_, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
importance_rf.head(15).sort_values().plot(kind="barh", color="#1f4e79")
plt.title("Feature Importance - Random Forest (Method 1)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "11_feature_importance_rf.png"))
plt.close()

# Method 2: XGBoost native importance
xgb_model = trained_models["XGBoost"]
importance_xgb = pd.Series(xgb_model.feature_importances_, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
importance_xgb.head(15).sort_values().plot(kind="barh", color="#c0392b")
plt.title("Feature Importance - XGBoost (Method 2)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "12_feature_importance_xgb.png"))
plt.close()

# Method 3: Permutation importance (model-agnostic, computed on best model)
print("Computing permutation importance (this may take a moment)...")
perm_result = permutation_importance(
    best_model, X_test_scaled, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
)
importance_perm = pd.Series(perm_result.importances_mean, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(8, 6))
importance_perm.head(15).sort_values().plot(kind="barh", color="#2e7d32")
plt.title(f"Permutation Importance - {best_model_name} (Method 3)")
plt.xlabel("Mean Importance Decrease")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "13_feature_importance_permutation.png"))
plt.close()

importance_summary = pd.DataFrame({
    "RandomForest": importance_rf,
    "XGBoost": importance_xgb,
    "Permutation": importance_perm,
}).fillna(0)
importance_summary.to_csv(os.path.join(BASE_DIR, "feature_importance_summary.csv"))

print("\nTop 10 features (Random Forest):")
print(importance_rf.head(10))

# ---------------------------------------------------------------------------
# 8. HR KPI SUMMARY (consumed by Streamlit dashboard)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("STEP 8: HR KPI Summary")
print("=" * 70)

kpis = {
    "total_employees": int(len(df_clean)),
    "attrition_count": int((df_clean["Attrition"] == "Yes").sum()),
    "attrition_rate_pct": round((df_clean["Attrition"] == "Yes").mean() * 100, 2),
    "avg_age": round(df_clean["Age"].mean(), 1),
    "avg_monthly_income": round(df_clean["MonthlyIncome"].mean(), 0),
    "avg_years_at_company": round(df_clean["YearsAtCompany"].mean(), 1),
    "avg_job_satisfaction": round(df_clean["JobSatisfaction"].mean(), 2),
    "overtime_attrition_rate_pct": round(
        (df_clean[df_clean["OverTime"] == "Yes"]["Attrition"] == "Yes").mean() * 100, 2
    ),
    "no_overtime_attrition_rate_pct": round(
        (df_clean[df_clean["OverTime"] == "No"]["Attrition"] == "Yes").mean() * 100, 2
    ),
    "attrition_by_department": (
        pd.crosstab(df_clean["Department"], df_clean["Attrition"], normalize="index")["Yes"] * 100
    ).round(2).to_dict(),
    "best_model": best_model_name,
    "best_model_roc_auc": round(results_df.loc[best_model_name, "ROC-AUC"], 4),
    "best_model_accuracy": round(results_df.loc[best_model_name, "Accuracy"], 4),
    "best_model_f1": round(results_df.loc[best_model_name, "F1-Score"], 4),
    "top_5_features": importance_rf.head(5).index.tolist(),
}

with open(os.path.join(BASE_DIR, "hr_kpis.json"), "w") as f:
    json.dump(kpis, f, indent=2)

print(json.dumps(kpis, indent=2))

print("\n" + "=" * 70)
print("PIPELINE COMPLETE")
print("=" * 70)
print(f"Plots saved to      : {PLOTS_DIR}")
print(f"Models saved to     : {MODELS_DIR}")
print(f"KPI summary saved to: {os.path.join(BASE_DIR, 'hr_kpis.json')}")
