import os
from typing import List
import pandas as pd
import numpy as np
import warnings
from dataclasses import replace
import datetime
from pathlib import Path
import pickle

def get_current_time():
    return datetime.datetime.strftime(datetime.datetime.now(), "%Y-%m-%d_%H-%M-%S")

def print_separation_line():
    print("\n", "-" * 30, "\n")

def find_shared_dfs_cols(df1, *args):
    return find_shared_cols(df1.columns, *[df.columns for df in args])

# NOTE: using sets for these methods changes the order of cols.
def find_all_cols(cols1, *args):
    cols = set(cols1)
    for more_cols in args:
        cols |= set(more_cols)
    return list(cols)

def find_shared_cols(cols1, *args):
    cols = set(cols1)
    for more_cols in args:
        cols &= set(more_cols)
    return list(cols)

def find_unshared_cols(cols1, *args):
    return list(
        set(find_all_cols(cols1, *args)) ^ set(find_shared_cols(cols1, *args))
    )

def find_shared_dtype_map(df, dtype_map):
    existing_cols = set(
        find_shared_cols(df.columns, dtype_map.keys())
    )
    return {
        col: dtype for col, dtype in dtype_map.items() if col in existing_cols
    }

def save_df_by_extension(df, path, extension):
    match extension:
        case 'csv':
            df.to_csv(path, index=None)
        case 'parquet':
            df.to_parquet(path, index=None)
        case _:
            raise ValueError(f"Unsupported file extension: {extension}")
        

def check_for_not_existing_cols(df, col_names):
    if isinstance(col_names, str):
        col_names = [col_names]

    # Set for O(1) performance.
    existing_cols = set(df.columns)
    sign = False
    for col_name in col_names:
        if col_name not in existing_cols:
            throw_col_not_exist_warning(col_name)
            sign = True

    return sign

def throw_col_not_exist_warning(col_name):
    warnings.warn(f"Column '{col_name}' not found in DataFrame.", UserWarning)


def is_bool_false(x):
    return pd.isna(x) or x == 0

def get_feat_nature_types(df):
    d = {}

    d['numeric_features'] = df.select_dtypes([np.number]).columns
    d['categorical_features'] = df.select_dtypes([np.object_, 'category']).columns
    d['boolean_features'] = df.select_dtypes([np.bool_]).columns
    return d


def modify_dataclass(dataclass, **kwargs):
    return replace(dataclass, **kwargs)

def get_obj_features(df: pd.DataFrame):
    return [c for c in df.columns if (
        pd.api.types.is_string_dtype(df[c])
    )]

def reset_cat_cols_dfs(dfs: List[pd.DataFrame]):
    for col in dfs[0].select_dtypes(['category']).columns:
        common_cat_values = pd.concat([pd.Series(df[col].cat.categories) for df in dfs]).unique()
        for i in range(len(dfs)):
            dfs[i][col] = pd.Categorical(dfs[i][col], categories=common_cat_values)
    return dfs

def save_model(model, path, overwrite: bool = False):
    if isinstance(path, str):
        path = Path(path)
    if os.path.exists(path):
        warnings.warn(f"File '{path}' already exists and will be overwritten.", UserWarning)
        if not overwrite:
            return 0

    with open(path, 'wb') as f:
        pickle.dump(model, f)

    return 1

def load_model(path):
    if isinstance(path, str):
        path = Path(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File '{path}' does not exist.")

    with open(path, 'rb') as f:
        model = pickle.load(f)

    return model

def to_pathlib_path(path):
    if isinstance(path, str):
        path = Path(path)
    return path

def execute_or_exists(executor, path, overwrite: bool = False):
    if not overwrite and os.path.exists(path):
        print(f"File '{path}' already exists. Skipping execution.")
        return 0
    
    result = executor()
    return 1

