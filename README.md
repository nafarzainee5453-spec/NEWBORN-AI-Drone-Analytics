
# NEWBORN AI – Drone Analytics and Health Prediction System

NEWBORN AI is a Python-based drone analytics project developed for Pearson BTEC HND Computing – Unit 24: Advanced Programming for Data Analysis.

The system combines customer feedback analytics with machine-learning-based drone problem identification and severity prediction in a Streamlit dashboard.

## Project Objectives

- Analyse customer reviews of DJI drone products.
- Identify customer sentiment and complaint categories.
- Generate improvement recommendations.
- Analyse product review performance.
- Identify possible drone problems from text descriptions.
- Estimate the severity of reported drone problems.
- Present analytical results through a Streamlit dashboard.

## System Architecture

The application contains two separate data pipelines.

### 1. Customer Feedback Analytics

Dataset: UCSD McAuley Lab Amazon Reviews 2023 – Electronics.

Processing includes:
- DJI product identification and filtering.
- Customer review extraction.
- Sentiment analysis.
- Complaint analysis.
- Improvement recommendations.
- Product review summaries.
- Monthly review trend analysis.

The final extracted DJI review dataset contains 66 reviews.

### 2. Drone Problem Prediction

Dataset: Mendeley – Dataset for Drone Problem Identification and Severity Estimation.

The machine-learning pipeline uses TF-IDF text features and classification algorithms.

Binary problem identification:
- Logistic Regression
- Test accuracy: 90%

Severity classification:
- Logistic Regression
- Linear Support Vector Machine
- Multinomial Naive Bayes

Best reported severity model: Linear SVM, with 73.07% accuracy and 0.6679 macro F1.

Severity classes: Low, Normal, Medium and High.

These datasets are separate and are not merged.

## Dashboard Features

The current dashboard code includes:

1. Dashboard Overview
2. Customer Sentiment
3. Complaint Analysis
4. AI Recommendations
5. Product Analysis
6. Drone Health Prediction

Monthly customer review trend analysis is also generated as a separate analytical output. Its dashboard integration should be verified before claiming it as an available dashboard page.

## Technologies Used

- Python 3.12
- Streamlit
- Pandas
- Scikit-learn
- Joblib
- TF-IDF
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes

## Project Structure

```text
NEWBORN-AI-Drone-Analytics/
├── 24_dji_analytics_dashboard.py
├── 25_test_saved_models.py
├── 26_review_trend_analysis.py
├── dji_analysis/
├── results/
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/nafarzainee5453-spec/NEWBORN-AI-Drone-Analytics.git
cd NEWBORN-AI-Drone-Analytics
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
python -m streamlit run 24_dji_analytics_dashboard.py
```

## Important Notes

- The dashboard requires its processed CSV files and trained model files.
- Original large datasets are not included in the repository.
- Drone problem predictions are based on written text descriptions, not live sensor telemetry.
- Model predictions are estimates and are not confirmed technical diagnoses.
- Results are based on the available datasets and should be interpreted with their limitations.

## Developer

NEWBORN AI – Academic Software Development Project  
Pearson BTEC HND Computing  
Unit 24 – Advanced Programming for Data Analysis
