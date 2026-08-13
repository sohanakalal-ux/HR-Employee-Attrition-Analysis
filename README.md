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


```text
🧹** Data Preprocessing**

The preprocessing stage prepares the HR dataset for analysis and machine learning.

Major preprocessing steps include:

Loading the employee dataset using Pandas.
Inspecting the dataset structure.
Checking data types and data quality.
Removing unnecessary or redundant columns where appropriate.
Handling categorical variables.
Encoding categorical features into numerical representations.
Separating input features from the target variable.
Preparing the cleaned dataset.
Splitting the dataset into training and testing sets.
Scaling numerical features where required.
Saving preprocessing artifacts for reuse during prediction.

The cleaned dataset is stored in:

data/hr_attrition_clean.csv

The preprocessing and model-building workflow is implemented in:

attrition_pipeline.py
🔍 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the distribution of employee attrition and identify patterns associated with employees leaving the organization.

The analysis includes:

Attrition Distribution

Examines the overall proportion of employees who stayed and employees who left.

Attrition by Department

Compares employee attrition across departments such as:

Sales
Research & Development
Human Resources

The analysis shows that Sales has the highest overall attrition rate at approximately 20.63% in the project analysis.

Age Distribution

Analyzes how employee age is distributed and how age relates to attrition.

Monthly Income vs Attrition

Examines the relationship between employee income levels and attrition.

Overtime Impact

Analyzes whether employees working overtime have a higher likelihood of leaving.

The project analysis indicates:

OverTime employees: approximately 30.53% attrition
Non-OverTime employees: approximately 10.44% attrition

This makes overtime one of the most important factors identified in the analysis.

Tenure vs Attrition

Examines whether years spent at the company are associated with employee turnover.

Job Satisfaction

Analyzes the relationship between employee satisfaction and attrition.

Correlation Analysis

A correlation heatmap is included to visualize relationships between numerical variables.

📈 Key HR Insights

The analysis provides several useful insights into employee attrition.

🏢 Department

Sales shows the highest overall attrition rate among the major departments analyzed.

⏱️ Overtime

Employees working overtime show substantially higher attrition compared with employees who do not work overtime.

💰 Monthly Income

Income is associated with employee retention patterns and is included among the important predictive variables.

📅 Career History

Variables such as the number of companies previously worked for and years since the last promotion provide useful information for understanding employee turnover.

😊 Job Satisfaction

Employee satisfaction-related variables are also considered when analyzing attrition patterns.

These findings demonstrate that employee attrition is influenced by multiple factors rather than a single variable.

🤖 Machine Learning Models

Four classification algorithms were implemented and compared:

1. Logistic Regression

Logistic Regression was used as an interpretable baseline classification model.

It estimates the probability of an employee belonging to the attrition class based on the input features.

2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees.

It is useful for capturing nonlinear relationships and interactions between employee characteristics.

3. Support Vector Machine (SVM)

Support Vector Machine identifies a decision boundary that separates the different classes.

It is particularly useful for classification problems involving multiple numerical and encoded features.

4. XGBoost

XGBoost is a gradient boosting algorithm that builds an ensemble of decision trees sequentially.

It is widely used for structured/tabular datasets and is included in this project for comparison with the other classifiers.

🏆 Model Evaluation

The models were evaluated using multiple classification metrics rather than relying only on accuracy.

Evaluation includes:

Accuracy
Precision
Recall
F1-score
ROC-AUC
ROC Curves
Confusion Matrices

The project stores model comparison results in:

model_comparison_results.csv
model_results.csv
Best Model

Based on the evaluation results included in this project:

Logistic Regression was selected as the best model.

The project reports:

ROC-AUC: 0.8074

The selected model is stored in:

models/best_model.pkl

The selected model name is stored in:

models/best_model_name.txt

with:

Logistic Regression

The model comparison process allows the final model to be selected based on measurable performance rather than choosing a model arbitrarily.

📊 Model Comparison

The Streamlit application includes a dedicated Model Performance section that allows the performance of the four classifiers to be compared.

The models evaluated are:

Logistic Regression
Random Forest
SVM
XGBoost

The application also provides visual comparisons through:

Model comparison charts
ROC curves
Confusion matrices

Individual confusion matrix plots are stored inside the plots/ directory.

📉 ROC Curves

Receiver Operating Characteristic (ROC) curves are used to evaluate how well the models distinguish between employees who are likely to leave and employees who are likely to remain.

ROC-AUC provides a threshold-independent measure of classification performance.

A higher ROC-AUC generally indicates better ability to distinguish between the two classes.

The project includes ROC curve visualizations for the trained models.

🧮 Confusion Matrix Analysis

Confusion matrices are included for each classification model.

The confusion matrix helps identify:

True Positives
True Negatives
False Positives
False Negatives

This is particularly important in attrition prediction because simply achieving high accuracy may not be enough.

For example, failing to identify an employee who is actually at risk of leaving can be more important from an HR analytics perspective than correctly identifying an employee who is likely to stay.

🧬 Feature Importance Analysis

Feature importance analysis is used to understand which employee characteristics contribute most strongly to the attrition prediction problem.

Instead of relying on only one feature importance technique, this project uses three independent approaches:

1. Random Forest Importance

Measures the contribution of features within the Random Forest model.

2. XGBoost Importance

Uses the trained XGBoost model to identify influential features.

3. Permutation Importance

Permutation Importance is a model-agnostic technique that measures how much model performance changes when individual features are randomly shuffled.

The project uses these methods to cross-check important attrition-related factors.

The Streamlit dashboard allows users to switch between:

Random Forest
XGBoost
Permutation Importance

The feature importance results are stored in:

feature_importance_summary.csv

Visualizations are available inside:

plots/
🖥️ Streamlit Web Application

The machine learning project has been extended into an interactive Streamlit web application.

The application provides a user-friendly dashboard for exploring employee attrition patterns and estimating attrition risk for an individual employee profile.

The application can be launched locally using:

streamlit run app.py

or, depending on the version of the application:

streamlit run streamlit_app.py

After launching, Streamlit provides a local address similar to:

http://localhost:8501

Opening this address in a web browser displays the interactive HR analytics dashboard.

📊 Streamlit Dashboard

The dashboard contains several major sections.

🔎 Filters

Users can filter the dashboard based on:

Department
Gender
Age Range

The displayed HR metrics and visualizations update according to the selected filters.

For example, the dashboard can display a filtered employee population such as:

Department: Research & Development
Gender: Female
Age Range: 18–60

The filtering allows HR-related patterns to be explored for specific employee groups.

📌 Key HR Metrics

The dashboard displays important summary metrics for the currently selected filtered dataset.

These include:

Total Employees

Number of employees included in the current filtered view.

Attrition Count

Number of employees who left the organization within the filtered dataset.

Attrition Rate

Percentage of employees who left.

Average Monthly Income

Average monthly income of employees in the selected group.

Average Tenure

Average number of years employees have spent with the company.

Average Job Satisfaction

Average job satisfaction score for the selected employee group.

The dashboard also highlights important overall findings such as department-level attrition and the impact of overtime.

📈 Attrition Overview

The Attrition Overview section provides visual analysis of employee turnover.

It includes:

Attrition Split

Shows the distribution between:

Employees who stayed
Employees who left
Attrition Rate by Department

Compares attrition rates between departments.

Age Distribution

Shows the distribution of employee ages.

Monthly Income vs Attrition

Explores differences in income among employees who stayed and employees who left.

OverTime Impact

Shows the difference in attrition between employees who work overtime and those who do not.

Tenure vs Attrition

Examines how employee tenure relates to attrition.

These charts help convert the raw HR dataset into easily understandable visual insights.

🧭 Turnover Drivers

The Turnover Drivers section focuses on identifying factors that are associated with employee attrition.

The dashboard provides:

Feature importance analysis
Random Forest importance
XGBoost importance
Permutation importance
Correlation heatmap

For example, the current permutation importance analysis identifies factors such as:

OverTime
YearsSinceLastPromotion
MaritalStatus
NumCompaniesWorked
MonthlyIncome

These rankings are intended to help understand model-driven patterns rather than establish direct causal relationships.

🤖 Model Performance

The Model Performance section allows users to examine how the different classification algorithms perform.

It includes:

Classifier Comparison

A comparison of the performance metrics of:

Logistic Regression
Random Forest
SVM
XGBoost
ROC Curves

Visual comparison of the ROC curves for the different models.

Confusion Matrices

Separate confusion matrices are displayed for:

Logistic Regression
Random Forest
SVM
XGBoost

This section helps demonstrate why model evaluation is an important part of a machine learning workflow.

🎯 Employee Attrition Risk Predictor

The Risk Predictor section allows users to enter an employee profile and estimate attrition risk.

The interface accepts employee information such as:

Age
Monthly Income
Years at Company
Department
OverTime
Job Satisfaction
Work-Life Balance
Job Role
Distance From Home
Number of Companies Worked
Total Working Years
Marital Status

After the employee information is entered, the application processes the values using the saved preprocessing artifacts and trained model.

The system then generates an ML-based attrition prediction.

The purpose of this feature is to demonstrate how a trained classification model can be integrated into an interactive application.

⚠️ The prediction is an analytical estimate produced by a machine learning model and should not be interpreted as a certainty that an employee will leave.

🗂️ Raw Data

The application also provides access to the processed HR dataset through the Raw Data section.

This allows users to inspect the underlying employee records used for analysis.

The dataset used by the project is stored in:

data/

The cleaned dataset is available as:

data/hr_attrition_clean.csv
🗃️ Project Structure
HR-Employee-Attrition-Analysis/
│
├── app.py
│   └── Main Streamlit HR analytics dashboard
│
├── streamlit_app.py
│   └── Streamlit application implementation
│
├── attrition_pipeline.py
│   └── Data preprocessing, model training and feature analysis
│
├── README.md
│   └── Project documentation
│
├── Employee_Attrition_Analysis_Report.docx
│   └── Detailed project report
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
│   ├── 01_attrition_distribution.png
│   ├── 02_attrition_by_department.png
│   ├── 03_age_distribution.png
│   ├── 04_income_by_attrition.png
│   ├── 04_income_vs_attrition.png
│   ├── 05_attrition_by_overtime.png
│   ├── 05_overtime_vs_attrition.png
│   ├── 06_correlation_heatmap.png
│   ├── 06_jobsatisfaction_vs_attrition.png
│   ├── 07_jobsatisfaction_attrition.png
│   ├── 07_tenure_vs_attrition.png
│   ├── 08_correlation_heatmap.png
│   ├── 08_model_comparison.png
│   ├── 09_model_comparison.png
│   ├── 09_roc_curves.png
│   ├── 10_confusion_matrix.png
│   ├── 10_roc_curves.png
│   ├── 11_feature_importance_rf.png
│   ├── 12_feature_importance_xgb.png
│   ├── 13_feature_importance_permutation.png
│   ├── cm_logistic_regression.png
│   ├── cm_random_forest.png
│   ├── cm_svm.png
│   └── cm_xgboost.png
│
├── feature_importance_summary.csv
├── hr_kpis.json
├── kpi_summary.json
├── model_comparison_results.csv
└── model_results.csv
🛠️ Technologies Used
Programming Language
Python
Data Analysis
Pandas
NumPy
Machine Learning
Scikit-learn
XGBoost
Data Visualization
Matplotlib
Seaborn
Plotly
Model Persistence
Joblib / Pickle
Web Application
Streamlit
Development Environment
Visual Studio Code
Version Control
Git
GitHub
📦 Installation

Clone the repository:

git clone https://github.com/sohanakalal-ux/HR-Employee-Attrition-Analysis.git

Navigate into the project directory:

cd HR-Employee-Attrition-Analysis

Install the required Python packages:

pip install pandas numpy scikit-learn matplotlib seaborn joblib xgboost streamlit plotly

If a requirements.txt file is available, the dependencies can instead be installed using:

pip install -r requirements.txt
▶️ Running the Streamlit Application

After navigating to the project folder, run:

streamlit run app.py

If using the alternate Streamlit application file:

streamlit run streamlit_app.py

Streamlit will start a local development server.

The application will normally be accessible at:

http://localhost:8501

Open the displayed local URL in a web browser.

🔁 How the Streamlit Application Works

The Streamlit application does not need to retrain all machine learning models every time a user opens the dashboard.

The workflow is:

Saved Dataset
     ↓
Saved Preprocessing Artifacts
     ↓
Saved Trained Model
     ↓
Streamlit Loads Artifacts
     ↓
User Selects Filters / Enters Employee Data
     ↓
Input Is Preprocessed
     ↓
Model Generates Prediction
     ↓
Prediction & Analytics Displayed

The saved model files inside the models/ directory allow the application to reuse previously trained models.

Important artifacts include:

models/best_model.pkl
models/scaler.pkl
models/label_encoders.pkl
models/feature_names.pkl

This makes the project closer to a practical machine learning deployment workflow.

🔐 Ethical Considerations

Employee attrition prediction involves sensitive workplace-related information and therefore requires responsible use.

1. No Automated Employment Decisions

The model should not be used to automatically fire, reject, demote, penalize, or otherwise make employment decisions about an individual.

2. Prediction Is Not Certainty

A machine learning prediction represents a statistical estimate based on patterns in historical data.

It does not mean that an employee will definitely leave the organization.

3. Potential Bias

Historical employee datasets may contain patterns that reflect organizational or demographic biases.

A real-world system would require fairness testing and careful monitoring before being used operationally.

4. Human Oversight

Any practical HR analytics system should support human decision-making rather than replace appropriate HR judgment.

5. Privacy

Real employee records may contain confidential personal and employment information.

Any real-world deployment would require appropriate access controls, security measures, data governance, and compliance with applicable privacy regulations.

6. Responsible Interpretation

Feature importance indicates which variables are useful to the model's predictions. It does not necessarily prove that those variables directly cause employees to resign.

For example, identifying overtime as an important predictive factor does not by itself establish a causal relationship.

⚠️ Disclaimer

This project is an educational HR analytics and machine learning demonstration.

The attrition predictions generated by the application are statistical model outputs and should not be treated as definitive predictions about individual employees.

The system should not be used as the sole basis for hiring, firing, promotion, compensation, disciplinary, or other employment decisions.

Real-world HR deployment would require appropriate validation, fairness assessment, privacy protection, human oversight, and organizational governance.

📚 Key Learning Outcomes

Through this project, I gained practical experience in:

HR analytics
Employee attrition analysis
Data cleaning
Data preprocessing
Exploratory Data Analysis
Categorical variable encoding
Feature scaling
Classification algorithms
Logistic Regression
Random Forest
Support Vector Machine
XGBoost
Model comparison
Accuracy evaluation
Precision and recall analysis
F1-score analysis
ROC-AUC evaluation
ROC curve analysis
Confusion matrix interpretation
Feature importance analysis
Permutation importance
Model persistence
Joblib/Pickle
Streamlit application development
Interactive dashboard development
Data visualization
Git and GitHub
Responsible machine learning
Ethical considerations in HR analytics
💼 Internship Context

This project was developed as part of my Data Analytics Internship at Codec Technologies.

The project demonstrates the practical application of data analytics and machine learning techniques to an HR-related business problem.

The work covers the complete workflow from:

Raw HR Data → Data Cleaning → Exploratory Analysis → Feature Preparation → Machine Learning → Model Evaluation → Feature Importance → Model Persistence → Streamlit Deployment

This provides practical exposure to both analytical and application-oriented aspects of machine learning.

🚀 Future Improvements

Potential improvements to the project include:

Hyperparameter tuning for all classification models.
Cross-validation for more robust model evaluation.
Testing additional machine learning algorithms.
Improving class imbalance handling.
More detailed fairness and bias analysis.
Explainable AI using SHAP or similar techniques.
Interactive employee-level explanation of predictions.
Model monitoring and drift detection.
Automated data validation.
Secure cloud deployment.
Role-based access for HR users.
Database integration for authorized organizational data.
More advanced HR KPI analysis.
Time-based employee turnover analysis.
External validation using additional HR datasets.
Improved dashboard customization and reporting.
Exportable analytical reports.
⭐ Project Summary

This project demonstrates an end-to-end machine learning solution for analyzing employee attrition.

The project combines:

HR Dataset → Data Preprocessing → Exploratory Data Analysis → Attrition Insights → Multiple Classification Models → Model Evaluation → Feature Importance → Best Model Selection → Saved ML Artifacts → Streamlit Dashboard → Interactive Risk Prediction

The analysis identifies important employee and workplace factors associated with attrition and demonstrates how machine learning can be integrated into an interactive HR analytics application.

The Streamlit dashboard allows users to explore employee attrition patterns, compare machine learning models, examine important turnover drivers, filter HR metrics, inspect raw data, and generate an estimated attrition risk for an employee profile.

Overall, the project demonstrates how data analytics, machine learning, visualization, and interactive application development can be combined to create a complete HR predictive analytics workflow while emphasizing responsible and ethical use of employee data.

👩‍💻 Author

Sohana Kalal

B.Tech — Computer Science & Engineering
Artificial Intelligence & Machine Learning

Project

HR Employee Attrition Analysis

Internship

Data Analytics Internship — Codec Technologies

Technologies

Python | Pandas | NumPy | Scikit-learn | XGBoost | Matplotlib | Seaborn | Plotly | Streamlit | Git | GitHub
