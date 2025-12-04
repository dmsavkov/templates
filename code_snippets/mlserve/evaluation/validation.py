from sklearn.model_selection import train_test_split
from sklearn.model_selection import KFold, RepeatedKFold

from ..analysis.adv_cv import AdversarialCV

def test_cvs_representativeness(X_train, y_train, cvs, model):
    scores = []

    for cv in cvs:
        score = 0
        for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):

            adv_cv = AdversarialCV(model)
            
            fold_scores = adv_cv.make_cv(X_train.iloc[train_idx], X_train.iloc[val_idx], cv=3, shuffle=True)
            print(f"Fold {fold + 1} Adversarial AUC: {fold_scores.mean():.4f}")
            score += fold_scores.mean() / cv.get_n_splits()
            
        print(f"Overall Adversarial AUC: {score:.4f}")

        scores.append(score)

    return scores

def get_mini_split(train_df, random_state=42):
    n_samples = 5000
    sampled = train_df.sample(n_samples, random_state=random_state)
    train_mini, val_mini = train_test_split(sampled, test_size=0.5, random_state=random_state)
    return train_mini, val_mini

def get_cv_metadata(cv):
    n_repeats = getattr(cv, 'n_repeats', 1)
    n_splits = cv.get_n_splits() if hasattr(cv, 'get_n_splits') else 1
    
    return {
        "n_splits": int(n_splits / n_repeats),  # Sklearn multiplies by n_repeats.
        "n_repeats": n_repeats
    }
    

def test_get_cv_metadata():
    rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)
    kf = KFold(n_splits=3, shuffle=True, random_state=42)

    rkf_meta = get_cv_metadata(rkf)
    kf_meta = get_cv_metadata(kf)

    assert rkf_meta == {"n_splits": 5, "n_repeats": 3}, "RepeatedKFold metadata mismatch"
    assert kf_meta == {"n_splits": 3, "n_repeats": 1}, "KFold metadata mismatch"

if __name__ == "__main__":
    test_get_cv_metadata()

    print("All tests passed.")