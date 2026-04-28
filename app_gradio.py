import gradio as gr
import pandas as pd
import joblib
import os

model = joblib.load("xgboost_german_credit_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")
metrics = joblib.load("metrics.pkl")


def prepare_input(age, credit_amount, duration, sex, housing, job):
    data = {
        "Age": age,
        "CreditAmount": credit_amount,
        "Duration": duration,
        "Sex": sex,
        "Housing": housing,
        "Job": job,
        "Status": "A14",
        "CreditHistory": "A32",
        "Purpose": "A43",
        "Savings": "A65",
        "Employment": "A73",
        "InstallmentRate": 2,
        "PersonalStatusSex": "A93" if sex == "male" else "A92",
        "OtherDebtors": "A101",
        "ResidenceSince": 2,
        "Property": "A121",
        "OtherInstallmentPlans": "A143",
        "ExistingCredits": 1,
        "PeopleLiable": 1,
        "Telephone": "A191",
        "ForeignWorker": "A201",
        "sensitive_attr": 1 if sex == "male" else 0
    }

    df = pd.DataFrame([data])
    df = pd.get_dummies(df)
    df = df.reindex(columns=feature_columns, fill_value=0)

    return df


def predict_credit(age, credit_amount, duration, sex, housing, job):
    df = prepare_input(age, credit_amount, duration, sex, housing, job)

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    if prediction == 1:
        result = "APPROVED / GOOD CREDIT RISK"
        decision_html = f"""
        <div style='background:#123524;padding:25px;border-radius:15px;border:2px solid #22c55e'>
            <h2 style='color:#22c55e'>✅ Loan Risk Status: GOOD</h2>
            <h3 style='color:white'>Approval Confidence: {probability * 100:.2f}%</h3>
            <p style='color:#d1fae5'>This applicant is predicted as a low-risk credit profile.</p>
        </div>
        """
    else:
        result = "REJECTED / BAD CREDIT RISK"
        decision_html = f"""
        <div style='background:#3f1212;padding:25px;border-radius:15px;border:2px solid #ef4444'>
            <h2 style='color:#ef4444'>⚠️ Loan Risk Status: BAD</h2>
            <h3 style='color:white'>Good Credit Probability: {probability * 100:.2f}%</h3>
            <p style='color:#fee2e2'>This applicant is predicted as a high-risk credit profile.</p>
        </div>
        """

    metrics_text = f"""
Accuracy: {metrics['accuracy']:.4f}
AUC Score: {metrics['auc']:.4f}
Demographic Parity Difference: {metrics['demographic_parity_difference']:.4f}
Equalized Odds Difference: {metrics['equalized_odds_difference']:.4f}
"""

    explanation = f"""
Prediction: {result}

Input Summary:
Age: {age}
Credit Amount: {credit_amount}
Duration: {duration} months
Sex: {sex}
Housing: {housing}
Job Level: {job}

Model Explanation:
The model uses financial and demographic features from the UCI German Credit Dataset.
XGBoost predicts whether the credit profile is good or bad.
Fairness metrics are used to check bias between sensitive groups.
SHAP explanation graph is generated separately as shap_summary.png.
"""

    with open("credit_report.txt", "w") as f:
        f.write("Fair Credit Scoring Report\n")
        f.write("==========================\n\n")
        f.write(explanation)
        f.write("\n\nModel Metrics:\n")
        f.write(metrics_text)

    return decision_html, round(float(probability), 4), metrics_text, explanation, "credit_report.txt"


with gr.Blocks(theme=gr.themes.Soft()) as app:
    gr.Markdown(
        """
        # 🏦 Fair Credit Scoring System  
        ### XGBoost + UCI German Credit Dataset + SHAP + Fairness Metrics
        """
    )

    with gr.Row():
        with gr.Column():
            gr.Markdown("## Applicant Details")

            age = gr.Number(label="Age", value=30)
            credit_amount = gr.Number(label="Credit Amount", value=3000)
            duration = gr.Number(label="Duration in Months", value=24)
            sex = gr.Dropdown(["male", "female"], label="Sex", value="male")
            housing = gr.Dropdown(["own", "rent", "free"], label="Housing", value="own")
            job = gr.Number(label="Job Level", value=2)

            submit = gr.Button("Predict Credit Risk", variant="primary")

        with gr.Column():
            gr.Markdown("## Prediction Result")

            decision = gr.HTML(label="Decision Card")
            probability = gr.Number(label="Good Credit Probability")
            metrics_box = gr.Textbox(label="Model Fairness & Performance Metrics", lines=6)

    gr.Markdown("## Explanation Report")
    explanation_box = gr.Textbox(label="Explanation", lines=12)

    gr.Markdown("## Generated Model Charts")

    with gr.Row():
        if os.path.exists("confusion_matrix.png"):
            gr.Image("confusion_matrix.png", label="Confusion Matrix")

        if os.path.exists("roc_curve.png"):
            gr.Image("roc_curve.png", label="ROC Curve")

        if os.path.exists("shap_summary.png"):
            gr.Image("shap_summary.png", label="SHAP Summary")

    report_file = gr.File(label="Download Credit Report")

    submit.click(
        fn=predict_credit,
        inputs=[age, credit_amount, duration, sex, housing, job],
        outputs=[decision, probability, metrics_box, explanation_box, report_file]
    )

app.launch()