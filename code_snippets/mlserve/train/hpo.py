import time
from functools import partial

import optuna
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier


# Map model_name -> builder
_MODEL_BUILDERS = {
    "lightgbm": lambda params: LGBMClassifier(**params),
    "ensemble_forest": lambda params: RandomForestClassifier(**params),
    "xgboost": lambda params: XGBClassifier(**params),
}

# Map model_name -> param space (single-value params use single-option suggest_categorical)
_PARAM_SPACES = {
    "lightgbm": lambda trial: {
        "objective": trial.suggest_categorical("objective", ["binary"]),
        "metric": trial.suggest_categorical("metric", ["auc"]),
        "verbosity": trial.suggest_categorical("verbosity", [-1]),
        "boosting_type": trial.suggest_categorical("boosting_type", ["gbdt"]),
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "num_leaves": trial.suggest_int("num_leaves", 20, 150),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
    },
    "ensemble_forest": lambda trial: {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
    },
    "xgboost": lambda trial: {
        "objective": trial.suggest_categorical("objective", ["binary:logistic"]),
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 2.0),
    },
}


def _space_for_model(model_name: str):
    if model_name not in _PARAM_SPACES:
        raise ValueError(f"Unsupported model type for optimization: {model_name}")
    return _PARAM_SPACES[model_name]


def _build_model(model_name: str, params: dict):
    if model_name not in _MODEL_BUILDERS:
        raise ValueError(f"Unsupported model type for optimization: {model_name}")
    return _MODEL_BUILDERS[model_name](params)


class SimpleHPO:
    def __init__(self, X, y, scoring: str, direction: str = "maximize", cv: int = 5, random_state: int = 42):
        self.X = X
        self.y = y
        self.scoring = scoring
        self.direction = direction
        self.cv = cv
        self.random_state = random_state

    def _objective(self, trial, model_name: str):
        params = _space_for_model(model_name)(trial)
        params["random_state"] = self.random_state
        model = _build_model(model_name, params)
        scores = cross_val_score(model, self.X, self.y, cv=self.cv, scoring=self.scoring)
        return scores.mean()

    def optimize(self, model_name: str = "lightgbm", n_trials: int = 50):
        start = time.time()
        study = optuna.create_study(direction=self.direction)
        study.optimize(partial(self._objective, model_name=model_name), n_trials=n_trials)
        best_params = study.best_params | {"random_state": self.random_state}
        best_model = _build_model(model_name, best_params).fit(self.X, self.y)
        return {
            "model": best_model,
            "best_score": study.best_value,
            "best_params": best_params,
            "elapsed_sec": time.time() - start,
            "cv_folds": self.cv,
        }