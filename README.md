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

🧹 Data Processing

The data preprocessing stage includes:

Loading the HR dataset using Pandas.
Inspecting data types and dataset structure.
Cleaning and preparing the dataset.
Encoding categorical variables.
Separating features and target variable.
Splitting data into training and testing sets.
Scaling features where required.
Saving preprocessing artifacts for later predictions.

The cleaned dataset is stored in:

data/hr_attrition_clean.csv

The main machine learning pipeline is implemented in:

attrition_pipeline.py
📈 Exploratory Data Analysis

EDA was performed to understand employee attrition patterns using charts and statistical analysis.

The project analyzes:

Overall attrition distribution
Attrition by department
Age distribution
Monthly income vs attrition
Overtime vs attrition
Job satisfaction
Tenure vs attrition
Correlation between numerical features
Key Insights

The analysis shows that:

Sales has the highest overall attrition rate at approximately 20.63%.
Employees working OverTime have approximately 30.53% attrition, compared with 10.44% for non-OverTime employees.
Factors such as OverTime, YearsSinceLastPromotion, MaritalStatus, NumCompaniesWorked, and MonthlyIncome are among the important predictive factors identified by the analysis.
🤖 Machine Learning Models

Four classification algorithms were trained and compared:

Logistic Regression

Used as an interpretable baseline classification model.

Random Forest

An ensemble model that combines multiple decision trees.

Support Vector Machine (SVM)

A classification algorithm that finds an optimal decision boundary between classes.

XGBoost

A gradient boosting algorithm commonly used for structured/tabular datasets.

🏆 Model Evaluation

The models were evaluated using:

Accuracy
Precision
Recall
F1-score
ROC-AUC
ROC Curves
Confusion Matrices

The model results are stored in:

model_comparison_results.csv
model_results.csv
Best Model

Based on the project's evaluation results:

Logistic Regression

ROC-AUC: 0.8074

The selected model is stored in:

models/best_model.pkl

The selected model name is stored in:

models/best_model_name.txt
🧬 Feature Importance Analysis

Three different methods were used to understand important attrition-related features:

Random Forest Importance
XGBoost Importance
Permutation Importance

This allows the important factors to be cross-checked using different techniques.

The results are stored in:

feature_importance_summary.csv

Visualizations are available in the:

plots/

folder.

🖥️ Streamlit Web Application

The project includes an interactive Streamlit dashboard.

The dashboard allows users to:

Filter employees by Department, Gender, and Age.
View important HR metrics.
Analyze attrition patterns.
Explore turnover drivers.
Compare machine learning models.
View ROC curves.
View confusion matrices.
Explore feature importance.
Inspect raw employee data.
Predict attrition risk for an employee profile.
📌 Dashboard Sections

The Streamlit application contains:

📈 Attrition Overview

Displays attrition distribution, department-wise attrition, age distribution, income, overtime impact, and tenure analysis.

🧭 Turnover Drivers

Shows the important factors associated with employee attrition using Random Forest, XGBoost, and Permutation Importance.

🤖 Model Performance

Compares Logistic Regression, Random Forest, SVM, and XGBoost using model metrics, ROC curves, and confusion matrices.

🎯 Risk Predictor

Allows users to enter employee information such as:

Age
Monthly Income
Years at Company
Department
OverTime
Job Satisfaction
Work-Life Balance
Job Role
Distance From Home
NumCompaniesWorked
Total Working Years
Marital Status

The trained model then generates an estimated employee attrition risk.

🗂️ Raw Data

Allows users to view the employee dataset used in the analysis.

▶️ Running the Streamlit Application

Install the required packages:

pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost streamlit plotly

Run the application from the project directory:

streamlit run app.py

If using the alternate application file:

streamlit run streamlit_app.py

The application will open at:

http://localhost:8501

The application loads the previously trained models and preprocessing files from the models/ directory instead of retraining the models every time.

🗂️ Project Structure
HR-Employee-Attrition-Analysis/
│
├── app.py
├── streamlit_app.py
├── attrition_pipeline.py
├── README.md
├── Employee_Attrition_Analysis_Report.docx
│
├── data/
│   ├── hr_attrition.csv
│   └── hr_attrition_clean.csv
│
├── models/
│   ├── best_model.pkl
│   ├── best_model_name.txt
│   ├── feature_names.pkl
│   ├── label_encoders.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   ├── svm.pkl
│   └── xgboost.pkl
│
├── plots/
│   └── Analysis and model evaluation charts
│
├── feature_importance_summary.csv
├── hr_kpis.json
├── kpi_summary.json
├── model_comparison_results.csv
└── model_results.csv
🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
XGBoost
Matplotlib
Seaborn
Plotly
Streamlit
Joblib
Git & GitHub
Visual Studio Code
🔐 Ethical Considerations

Employee attrition prediction should be used responsibly.

Predictions are statistical estimates, not certainties.
The model should not automatically determine hiring, firing, promotion, or compensation decisions.
Historical datasets may contain biases.
Feature importance indicates model relationships and does not necessarily prove causation.
Real-world deployment would require privacy protection, fairness testing, human oversight, and proper organizational governance.
📚 Key Learning Outcomes

This project provided practical experience in:

HR data analysis
Data cleaning and preprocessing
Exploratory Data Analysis
Feature encoding and scaling
Classification algorithms
Model comparison
ROC-AUC evaluation
Confusion matrix analysis
Feature importance
Permutation importance
Model persistence
Streamlit dashboard development
Interactive machine learning applications
Git and GitHub
Responsible AI and ethical ML
💼 Internship Context

This project was developed as part of my Data Analytics Internship at Codec Technologies.

It demonstrates the complete process of transforming raw HR data into an analytical and predictive machine learning application.

🚀 Future Improvements

Future improvements may include:

Hyperparameter tuning
Cross-validation
SHAP-based explainability
Fairness and bias analysis
Additional HR datasets
Model monitoring
Secure cloud deployment
Advanced HR analytics
Improved prediction explanations
⭐ Project Summary

This project demonstrates an end-to-end HR Employee Attrition Analytics and Prediction System.

Data → Processing → EDA → Machine Learning → Model Evaluation → Feature Importance → Best Model → Streamlit Dashboard → Risk Prediction

The project combines data analytics, machine learning, visualization, and interactive web application development to provide insights into employee attrition and demonstrate how predictive analytics can be applied to HR data.

👩‍💻 Author

Sohana Kalal

B.Tech — Computer Science & Engineering
Artificial Intelligence & Machine Learning

Data Analytics Internship — Codec Technologies

Project: HR Employee Attrition Analysis
