from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, mean_squared_error, accuracy_score

METRICS_DISPATCHER = {
    "accuracy": accuracy_score,
    "mse": mean_squared_error,
    'roc_auc': roc_auc_score
}

MODEL_DISPATCHER = {
    "logistic": LogisticRegression,
    "lgbm": LGBMClassifier
}