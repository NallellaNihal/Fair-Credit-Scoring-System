import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import shap

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference


def load_german_credit():
    columns = [
        "Status", "Duration", "CreditHistory", "Purpose",
        "CreditAmount", "Savings", "Employment",
        "InstallmentRate", "PersonalStatusSex",
        "OtherDebtors", "ResidenceSince", "Property",
        "Age", "OtherInstallmentPlans", "Housing",
        "ExistingCredits", "Job", "PeopleLiable",
        "Telephone", "ForeignWorker", "Risk"
    ]

    df = pd.read_csv("german.data", sep=" ", header=None, names=columns)

    df["target"] = df["Risk"].map({1: 1, 2: 0})

    df["sensitive_attr"] = df["PersonalStatusSex"].apply(
        lambda x: 1 if x in ["A91", "A93", "A94"] else 0
    )

    df.drop(columns=["Risk"], inplace=True)

    X = df.drop(columns=["target"])
    y = df["target"]
    sensitive = df["sensitive_attr"]

    X = pd.get_dummies(X, drop_first=True)

    return X, y, sensitive


X, y, sensitive = load_german_credit()

X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive, test_size=0.2, random_state=42, stratify=y
)

model = XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, proba)

dp_diff = demographic_parity_difference(
    y_test,
    pred,
    sensitive_features=s_test
)

eo_diff = equalized_odds_difference(
    y_test,
    pred,
    sensitive_features=s_test
)

print("\nFinal XGBoost Results")
print("Accuracy:", round(accuracy, 4))
print("AUC:", round(auc, 4))
print("Demographic Parity Difference:", round(dp_diff, 4))
print("Equalized Odds Difference:", round(eo_diff, 4))

joblib.dump(model, "xgboost_german_credit_model.pkl")
joblib.dump(X.columns.tolist(), "feature_columns.pkl")

metrics = {
    "accuracy": accuracy,
    "auc": auc,
    "demographic_parity_difference": dp_diff,
    "equalized_odds_difference": eo_diff
}

joblib.dump(metrics, "metrics.pkl")

ConfusionMatrixDisplay.from_predictions(y_test, pred)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

RocCurveDisplay.from_predictions(y_test, proba)
plt.title("ROC Curve")
plt.savefig("roc_curve.png")
plt.close()

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

shap.summary_plot(shap_values, X_test, show=False)
plt.savefig("shap_summary.png", bbox_inches="tight")
plt.close()

print("\nSaved files:")
print("xgboost_german_credit_model.pkl")
print("feature_columns.pkl")
print("metrics.pkl")
print("confusion_matrix.png")
print("roc_curve.png")
print("shap_summary.png")