from sklearn.base import clone
import numpy as np

from mlserve.utils.scikit_dispatchers import METRICS_DISPATCHER

def run_single_fold(model, X_train, y_train, X_val, X_test):
    fold_model = clone(model)
    fold_model.fit(X_train, y_train)

    if hasattr(fold_model, "predict_proba"):
        proba_val = fold_model.predict_proba(X_val)
        proba_test = fold_model.predict_proba(X_test)

        # Binary: positive-class probability; Multiclass: hard labels
        if proba_val.shape[1] == 2:
            val_pred = proba_val[:, 1]
            test_pred = proba_test[:, 1]
        else:
            val_pred = proba_val.argmax(axis=1)
            test_pred = proba_test.argmax(axis=1)
    else:
        val_pred = fold_model.predict(X_val)
        test_pred = fold_model.predict(X_test)

    return val_pred, test_pred

def run_cv(X, y, test, model, cv, metric_fns):
    n_splits = cv.get_n_splits()
    oof = np.zeros(len(X))
    predictions = np.zeros(len(test))
    scores = np.zeros((len(metric_fns), n_splits))

    metric_fns = [
        METRICS_DISPATCHER[metric] if isinstance(metric, str) else metric for metric in metric_fns
    ]

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train_fold, y_train_fold = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        val_pred, test_pred = run_single_fold(
            model, X_train_fold, y_train_fold, X_val, test
        )

        oof[val_idx] = val_pred
        predictions += test_pred / n_splits

        for metric_idx, metric_fn in enumerate(metric_fns):
            scores[metric_idx, fold] = metric_fn(y_val, val_pred)
            print(f"Fold {fold + 1} - Metric {metric_idx}: {scores[metric_idx, fold]:.4f}")

    return {
        metric.__name__: {
            "score": scores[metric_idx, :].mean(),
            "std": float(np.std(scores[metric_idx, :])),
        } for metric_idx, metric in enumerate(metric_fns)
    } | {
        "oof": oof,
        "test_preds": predictions
    }



