import numpy as np


def demographic_parity_gap(y_pred, sensitive_attr):
    y_pred = np.array(y_pred)
    sensitive_attr = np.array(sensitive_attr)

    group0 = y_pred[sensitive_attr == 0]
    group1 = y_pred[sensitive_attr == 1]

    if len(group0) == 0 or len(group1) == 0:
        return 0.0

    return abs(group0.mean() - group1.mean())


def attention_faithfulness_loss(attention_weights):
    return attention_weights.var()


def counterfactual_stability_loss(pred_original, pred_counterfactual):
    return abs(pred_original - pred_counterfactual).mean()