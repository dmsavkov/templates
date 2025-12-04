from sklearn.base import clone
import numpy as np

def run_single_fold(model, X_train, y_train, X_val, X_test):
    fold_model = clone(model)
    fold_model.fit(X_train, y_train)

    if hasattr(fold_model, "predict_proba"):
        val_pred = fold_model.predict_proba(X_val)[:, 1]
        test_pred = fold_model.predict_proba(X_test)[:, 1]
    else:
        val_pred = fold_model.predict(X_val)
        test_pred = fold_model.predict(X_test)

    return val_pred, test_pred

def run_cv(X, y, test, model, cv, score_func):
    n_splits = cv.get_n_splits()
    oof = np.zeros(len(X))
    predictions = np.zeros(len(test))
    scores = np.zeros(n_splits)

    for fold, (train_idx, val_idx) in enumerate(cv.split(X, y)):
        X_train_fold, y_train_fold = X.iloc[train_idx], y.iloc[train_idx]
        X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

        val_pred, test_pred = run_single_fold(
            model, X_train_fold, y_train_fold, X_val, test
        )

        oof[val_idx] = val_pred
        predictions += test_pred / n_splits

        scores[fold] = score_func(y_val, val_pred)
        print(f"Fold {fold + 1} Score: {scores[fold]:.4f}")

    return {
        "score": scores.mean(),
        "std": float(np.std(scores)),
        "oof": oof,
        "test_preds": predictions,
        "fold_scores": scores,
    }



