import torch
import torch.nn as nn
import pandas as pd
import numpy as np

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from model import AttentionCreditModel
from fairness import demographic_parity_gap
from nsga_optimizer import run_nsga2


def generate_credit_dataset():
    columns = [
        "Status", "Duration", "CreditHistory", "Purpose",
        "CreditAmount", "Savings", "Employment",
        "InstallmentRate", "PersonalStatusSex",
        "OtherDebtors", "ResidenceSince", "Property",
        "Age", "OtherInstallmentPlans", "Housing",
        "ExistingCredits", "Job", "PeopleLiable",
        "Telephone", "ForeignWorker", "Risk"
    ]

    df = pd.read_csv(
        "german.data",
        sep=" ",
        header=None,
        names=columns
    )

    # Target column
    df["target"] = df["Risk"].map({
        1: 1,   # good
        2: 0    # bad
    })

    # Sensitive attribute (gender proxy)
    df["sensitive_attr"] = df["PersonalStatusSex"].apply(
        lambda x: 1 if x in ["A91", "A93", "A94"] else 0
    )

    df.drop(columns=["Risk"], inplace=True)

    # Convert categorical features
    df = pd.get_dummies(df, drop_first=True)

    return df

def train_model():
    df = generate_credit_dataset()

    X = df.drop(columns=["target"])
    y = df["target"]
    sensitive = df["sensitive_attr"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
        X_scaled, y, sensitive, test_size=0.2, random_state=42
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_train = torch.tensor(
        y_train.values.reshape(-1, 1),
        dtype=torch.float32
    )

    model = AttentionCreditModel(input_dim=X_train.shape[1])

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 30

    for epoch in range(epochs):
        model.train()

        optimizer.zero_grad()

        outputs, attention = model(X_train)

        classification_loss = criterion(outputs, y_train)
        faithfulness_loss = attention.var()

        total_loss = classification_loss + 0.1 * faithfulness_loss

        total_loss.backward()
        optimizer.step()

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {total_loss.item():.4f}"
        )

    model.eval()

    with torch.no_grad():
        predictions, attention_weights = model(X_test)

    pred_labels = (predictions.numpy() > 0.5).astype(int)

    acc = accuracy_score(y_test, pred_labels)
    auc = roc_auc_score(y_test, predictions.numpy())
    dp_gap = demographic_parity_gap(
        pred_labels.flatten(),
        s_test
    )

    print("\nFinal Results")
    print("Accuracy:", round(acc, 4))
    print("AUC:", round(auc, 4))
    print("Demographic Parity Gap:", round(dp_gap, 4))

    print("\nRunning NSGA-II optimisation...")
    weights, objectives = run_nsga2()

    print("\nBest Pareto Weight Combinations:")
    print(weights[:5])

    torch.save(model.state_dict(), "emoo_credit_model.pth")
    print("\nModel saved as emoo_credit_model.pth")


if __name__ == "__main__":
    train_model()