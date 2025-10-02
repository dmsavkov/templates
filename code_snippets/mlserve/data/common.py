import pandas as pd
from pathlib import Path
import numpy as np

from ..utils.common import find_shared_dtype_map

DEFAULT_LOAD_MAP = {}

def read_data(path, dtype: str | None = None, **kwargs):
    if isinstance(path, str):
        path = Path(path)
    suffix = path.suffix

    match suffix:
        case '.csv':
            df = pd.read_csv(path, **kwargs)
        case '.parquet':
            df = pd.read_parquet(path, **kwargs)
        case '.feather':
            df = pd.read_feather(path, **kwargs)
        case '.npy':
            df = np.load(path, **kwargs)
        case _:
            raise ValueError(f"Unsupported file extension: {suffix}")
        
    if dtype is not None:
        if dtype == 'default':
            dtype = DEFAULT_LOAD_MAP.copy()
        
        df = df.astype(
            find_shared_dtype_map(df, dtype)
        )
    
    return df

def save_pandas_data(data: pd.DataFrame | pd.Series, path: str | Path, 
                     compression: bool = False, **kwargs):
    if isinstance(path, str):
        path = Path(path)
    suffix = path.suffix
    kwargs['compression'] = 'zip' if compression else None

    match suffix:
        case '.csv':
            data.to_csv(path, **kwargs)
        case '.parquet':
            data.to_parquet(path, **kwargs)
        case '.feather':
            data.to_feather(path, **kwargs)
        case _:
            raise ValueError(f"Unsupported file extension: {suffix}")
    
    return 1