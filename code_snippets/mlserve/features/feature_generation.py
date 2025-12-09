import pandas as pd

def _bin_series(s: pd.Series, bins: int = 20):
    # Quantile bins; falls back to raw values if too few uniques
    uniq = s.dropna().nunique()
    if uniq <= bins:
        return s
    return pd.qcut(s, q=min(bins, uniq), duplicates="drop")

def _aggreate_on_external(grp, fn: str):
    match fn:
        case 'mean':
            return grp.mean()
        case 'count':
            return grp.size()
        case 'median':
            return grp.median()
        case 'std':
            return grp.std()
        case _:
            raise ValueError(f"Unsupported aggregation function: {fn}")

def add_external_aggregates(
    external: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    shared_cols: list[str],
    target_col: str,
    aggr_fns: list[str] = ['mean', 'count'],
    continuous_cols: set[str] | None = None,
    bins: int = 20,
):
    """
    For each feature in shared_cols:
      - if feature is continuous (in continuous_cols), bin it on external
      - compute group mean and count of target_col on external
      - map those stats into train/test
    Returns (train_with_feats, test_with_feats, new_cols).
    """
    continuous_cols = continuous_cols or set()
    train = train.copy()
    test = test.copy()
    new_cols: list[str] = []

    for feat in shared_cols:
        if feat in continuous_cols:
            external_key = _bin_series(external[feat], bins=bins)
            train_key = _bin_series(train[feat], bins=bins)
            test_key = _bin_series(test[feat], bins=bins)
        else:
            external_key = external[feat]
            train_key = train[feat]
            test_key = test[feat]

        grp = external.groupby(external_key, observed=False)[target_col]
        for fn in aggr_fns:
            aggr_map = _aggreate_on_external(grp, fn)
            col_name = f"{feat}_external_{fn}"
            train[col_name] = train_key.map(aggr_map)
            test[col_name] = test_key.map(aggr_map)
            new_cols.extend([col_name])

    return {
        "train": train,
        "test": test,
        "new_cols": new_cols
    }
