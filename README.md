# Fair Credit Scoring System

An explainable and fairness-aware credit risk prediction web app built using the **UCI German Credit Dataset**, **XGBoost**, **SHAP**, **Fairlearn**, and **Gradio**.

## Overview

This project predicts whether an applicant is a **good** or **bad** credit risk using real-world financial data from the UCI German Credit dataset.  
It also evaluates fairness across sensitive groups and provides explainability through SHAP-based feature importance.

The project includes:

- XGBoost-based credit risk classification
- Fairness evaluation using demographic parity and equalized odds
- SHAP explainability visualization
- Gradio-based web interface for interactive predictions
- Saved evaluation plots and downloadable prediction report

## Tech Stack

- Python
- XGBoost
- Pandas
- NumPy
- Scikit-learn
- Fairlearn
- SHAP
- Gradio
- Matplotlib

## Dataset

This project uses the **UCI German Credit Dataset**.

Files used:

- `german.data`
- `german.doc`

The dataset contains applicant information such as:

- Age
- Credit amount
- Duration
- Employment status
- Savings status
- Housing
- Credit history
- Personal status / sex
- Job type

Target label:

- `1` = Good credit risk
- `2` = Bad credit risk

## Project Structure

```text
Fair-Credit-Scoring-System/
│
├── app_gradio.py
├── train_xgboost.py
├── main.py
├── model.py
├── fairness.py
├── nsga_optimizer.py
├── requirements.txt
├── german.data
├── confusion_matrix.png
├── roc_curve.png
├── shap_summary.png
└── README.md
