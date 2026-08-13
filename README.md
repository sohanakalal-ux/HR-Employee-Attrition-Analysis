# 📊 Employee Attrition Analysis Using Machine Learning

### HR Analytics & Predictive Analytics | Data Analytics Internship — Codec Technologies

An end-to-end machine learning and data analytics project that analyzes employee attrition patterns, identifies the major factors associated with employee resignations, compares multiple classification algorithms, and predicts the likelihood of employee attrition using an interactive **Streamlit web application**.

The project combines data preprocessing, exploratory data analysis, statistical and visual analysis, machine learning, model evaluation, feature importance analysis, model persistence, and interactive prediction into a complete HR analytics workflow.

---

## 📌 Project Overview

Employee attrition is an important challenge for organizations because frequent employee turnover can increase recruitment costs, reduce productivity, affect team performance, and result in the loss of experienced employees.

This project uses machine learning and data analytics techniques to analyze employee characteristics and identify patterns associated with employee attrition.

The project is based on the **IBM HR Analytics Employee Attrition dataset**, which contains information about employees, their job characteristics, compensation, work environment, satisfaction, and whether they eventually left the organization.

The analysis focuses on answering two major questions:

1. **Why are employees leaving the organization?**
2. **Which employees may be at higher risk of leaving?**

To answer these questions, the project performs exploratory data analysis, identifies important attrition drivers, trains multiple classification models, evaluates their performance, and provides an interactive Streamlit dashboard for HR-oriented analysis and prediction.

> ⚠️ **Important:** This project is an educational and machine learning demonstration. Predictions should not be treated as definitive decisions about employees and should not be used as the sole basis for employment-related decisions.

---

## 🎯 Project Objectives

The main objectives of this project are to:

- Analyze employee attrition using a real-world HR analytics dataset.
- Understand the characteristics of employees who leave the organization.
- Perform data cleaning and preprocessing.
- Explore relationships between employee attributes and attrition.
- Identify important factors associated with employee resignation.
- Prepare HR data for machine learning.
- Train multiple classification algorithms.
- Compare the performance of different machine learning models.
- Evaluate models using appropriate classification metrics.
- Analyze feature importance using multiple independent methods.
- Select an appropriate model based on evaluation results.
- Save trained models and preprocessing artifacts for reuse.
- Develop an interactive Streamlit dashboard.
- Allow users to explore filtered HR analytics.
- Provide an employee-level attrition risk prediction interface.
- Demonstrate responsible use of machine learning in HR analytics.

---

## 📊 Dataset

### IBM HR Analytics Employee Attrition Dataset

The project uses the **IBM HR Analytics Employee Attrition & Performance dataset**.

The dataset contains:

- **1,470 employee records**
- **35 features**
- Employee demographic information
- Job-related information
- Compensation information
- Satisfaction-related attributes
- Work-life information
- Career history
- Attrition outcome

The dataset is commonly used for educational and machine learning applications involving employee turnover analysis.

### Important Employee Attributes

Some of the major variables used in the analysis include:

| Feature | Description |
|---|---|
| Age | Age of the employee |
| Attrition | Whether the employee left the organization |
| BusinessTravel | Frequency of business travel |
| DailyRate | Daily compensation rate |
| Department | Employee's department |
| DistanceFromHome | Distance between home and workplace |
| Education | Education level |
| EducationField | Field of education |
| EnvironmentSatisfaction | Satisfaction with the work environment |
| Gender | Employee gender |
| JobInvolvement | Level of involvement in the job |
| JobLevel | Employee's job level |
| JobRole | Employee's job role |
| JobSatisfaction | Employee's job satisfaction |
| MaritalStatus | Marital status |
| MonthlyIncome | Monthly income |
| NumCompaniesWorked | Number of companies previously worked for |
| OverTime | Whether the employee works overtime |
| PerformanceRating | Performance rating |
| RelationshipSatisfaction | Relationship satisfaction |
| TotalWorkingYears | Total years of work experience |
| TrainingTimesLastYear | Training sessions attended |
| WorkLifeBalance | Work-life balance rating |
| YearsAtCompany | Number of years at the current company |
| YearsInCurrentRole | Years in the current role |
| YearsSinceLastPromotion | Years since the last promotion |
| YearsWithCurrManager | Years working with the current manager |

### Target Variable

**Attrition**

- `Yes` → Employee left the organization
- `No` → Employee remained with the organization

---

## 🔄 Project Workflow

The complete project follows an end-to-end analytics and machine learning workflow:

```text
Raw HR Dataset
       ↓
Data Loading
       ↓
Data Cleaning & Preprocessing
       ↓
Exploratory Data Analysis
       ↓
Attrition Pattern Analysis
       ↓
Feature Preparation
       ↓
Encoding Categorical Variables
       ↓
Train/Test Split
       ↓
Feature Scaling
       ↓
Model Training
       ↓
Model Comparison
       ↓
Feature Importance Analysis
       ↓
Best Model Selection
       ↓
Model & Preprocessing Artifact Storage
       ↓
Streamlit Dashboard
       ↓
Interactive Employee Attrition Risk Prediction

kit-learn | XGBoost | Matplotlib | Seaborn | Plotly | Streamlit | Git | GitHub
