import pandas as pd
from pathlib import Path
from ..utils.common import find_shared_dtype_map

DEFAULT_LOAD_MAP = {}

def read_data(path, dtype: str | None ='default', **kwargs):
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
        case _:
            raise ValueError(f"Unsupported file extension: {suffix}")
        
    if dtype is not None:
        if dtype == 'default':
            dtype = DEFAULT_LOAD_MAP.copy()
        
        df = df.astype(
            find_shared_dtype_map(df, dtype)
        )
    
    return df