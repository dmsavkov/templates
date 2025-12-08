import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# TODO: also convert all object with cols to category, cols with 2 unique values to boolean

class ConvertDtypeNumber(BaseEstimator, TransformerMixin):
    """
    A scikit-learn transformer to downcast numeric columns of a DataFrame 
    to the most memory-efficient dtype.
    """
    def __init__(self, columns=None, verbose=False) -> None:
        self.columns = columns
        self.verbose = verbose
        self.available_float_dtypes = [np.float32, np.float64]
        self.available_int_dtypes = [np.int8, np.int16, np.int32, np.int64]
        self.available_uint_dtypes = [np.uint8, np.uint16, np.uint32, np.uint64]
        self.available_nullable_int_dtypes = [pd.Int8Dtype(), pd.Int16Dtype(), pd.Int32Dtype(), pd.Int64Dtype()]

    def fit(self, X: pd.DataFrame, y=None):
        if self.columns is None:
            self.columns_ = X.select_dtypes(include=np.number).columns.tolist()
        elif isinstance(self.columns, str):
            self.columns_ = [self.columns]
        else:
            self.columns_ = list(self.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_copy = X.copy()
        for col in self.columns_:
            if col not in X_copy.columns:
                continue
            
            series = X_copy[col]
            original_dtype = series.dtype
            
            self._mn, self._mx = series.min(), series.max()

            if pd.api.types.is_integer_dtype(original_dtype):
                series = self._convert_int(series)
            
            elif pd.api.types.is_float_dtype(original_dtype):
                if self._is_float_convertable_to_int(series):
                    series = self._convert_int(series)
                else:
                    series = self._convert_float(series)
            
            if self.verbose and original_dtype != series.dtype:
                print(f"Column '{col}': Dtype {original_dtype} converted to {series.dtype}")

            X_copy[col] = series
            
        return X_copy

    def _get_dtype_mn_mx(self, dtype): 
        if isinstance(dtype, pd.api.extensions.ExtensionDtype):
            return np.iinfo(dtype.numpy_dtype).min, np.iinfo(dtype.numpy_dtype).max
        elif np.issubdtype(dtype, np.integer):
            return np.iinfo(dtype).min, np.iinfo(dtype).max
        elif np.issubdtype(dtype, np.floating):
            return np.finfo(dtype).min, np.finfo(dtype).max
        else:
            raise ValueError(f"Unsupported dtype to get min/max from: {dtype}")

    def _is_float_convertable_to_int(self, series: pd.Series) -> bool:
        notna_series = series.dropna()
        if notna_series.empty:
            return True # Can be converted if all are NaN
        return (notna_series == notna_series.astype(int)).all()

    def _convert_float(self, series: pd.Series) -> pd.Series:
        for dtype in self.available_float_dtypes:
            dtype_mn, dtype_mx = self._get_dtype_mn_mx(dtype)
            if self._mn >= dtype_mn and self._mx <= dtype_mx:
                return series.astype(dtype)
        return series

    def _convert_int(self, series: pd.Series) -> pd.Series:
        has_nan = series.isnull().any()
        has_negative = self._mn < 0
        
        if has_nan:
            dtypes = self.available_nullable_int_dtypes
        elif not has_negative:
            dtypes = self.available_uint_dtypes
        else:
            dtypes = self.available_int_dtypes
        
        for dtype in dtypes:
            dtype_mn, dtype_mx = self._get_dtype_mn_mx(dtype)
            if self._mn >= dtype_mn and self._mx <= dtype_mx:
                return series.astype(dtype)
        return series