import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold

from ..utils.scikit_dispatchers import MODEL_DISPATCHER


class AdversarialCV:
    """
    Adversarial validation to gauge similarity between two datasets.

    - Concatenates df1 (label 0) and df2 (label 1)
    - Trains a classifier to separate them
    - Reports ROC AUC per fold (higher = more separable = less representative)
    """

    def __init__(self, model: BaseEstimator | str = None, rseed: int = 42, verbose: int = 0):
        if model is None:
            model = LogisticRegression(max_iter=200, n_jobs=-1)
        if isinstance(model, str):
            model = MODEL_DISPATCHER[model](random_state=rseed, verbose=verbose)
        self.model = clone(model)
        self.rseed = rseed
        self.verbose = verbose

    def make_cv(
        self,
        df1: pd.DataFrame,
        df2: pd.DataFrame,
        cv: int = 5,
        stratified: bool = True,
        return_models: bool = False,
    ):
        # align columns
        common_cols = list(set(df1.columns) & set(df2.columns))
        df1 = df1[common_cols].copy()
        df2 = df2[common_cols].copy()

        df1["__is_test__"] = 0
        df2["__is_test__"] = 1
        df = pd.concat([df1, df2], axis=0)
        X, y = df.drop(columns="__is_test__"), df["__is_test__"]

        splitter = (
            StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.rseed)
            if stratified
            else KFold(n_splits=cv, shuffle=True, random_state=self.rseed)
        )

        scores = np.zeros(cv)
        models = []

        for i, (tr, va) in enumerate(splitter.split(X, y)):
            m = clone(self.model)
            m.fit(X.iloc[tr], y.iloc[tr])

            if hasattr(m, "predict_proba"):
                pred = m.predict_proba(X.iloc[va])[:, 1]
            else:
                pred = m.predict(X.iloc[va])

            scores[i] = roc_auc_score(y.iloc[va], pred)
            if return_models:
                models.append(m)

            if self.verbose:
                print(f"Fold {i+1}/{cv} AUC: {scores[i]:.4f}")

        return (scores, models) if return_models else scores