import numpy as np
import pandas as pd

# TODO: dataframe converter
# TODO: categorical converter

class InferDtypeConverter:
    def __init__(self, series) -> None:
        self.series = series

    def convert_series(self):
        pass

class ConvertDtypeNumber(InferDtypeConverter):
    def __init__(self, series) -> None:
        super().__init__(series)
        self._init_mn_mx()

        self.available_float_dtypes = [np.float32, np.float64]
        self.available_int_dtypes = [np.int8, np.int16, np.int32, np.int64]
        self.available_uint_dtypes = [np.uint8, np.uint16, np.uint32, np.uint64]
        self.available_nullable_int_dtypes = [pd.Int8Dtype(), pd.Int16Dtype(), pd.Int32Dtype(), pd.Int64Dtype()]

    def _init_mn_mx(self):
        self.mn, self.mx = self.series.min(), self.series.max()

    def _get_dtype_mn_mx(self, dtype): 
        if dtype in self.available_nullable_int_dtypes:
            return np.iinfo(dtype.type).min, np.iinfo(dtype.type).max
        elif dtype in self.available_int_dtypes + self.available_uint_dtypes:
            return np.iinfo(dtype).min, np.iinfo(dtype).max
        elif dtype in self.available_float_dtypes:
            return np.finfo(dtype).min, np.finfo(dtype).max
        else:
            raise ValueError(f"Unsupported dtype to convert into: {dtype}")

    def convert_series(self):
        dtype = self.series.dtype
        if np.issubdtype(dtype, np.integer):
            self._convert_int()
        
        elif np.issubdtype(dtype, np.floating):
            convertable = self._is_float_convertable_to_int()
            if convertable:
                self._convert_int()
            else:
                self._convert_float()

        else:
            raise ValueError(f"Unsupported dtype to convert from: {dtype}")
        
        print('Dtype {dtype} converted to {new_dtype}'.format(
            dtype=dtype, new_dtype=self.series.dtype))
        return self.series

    def _is_float_convertable_to_int(self):
        notna_series = self.series.dropna()
        return (notna_series == notna_series.astype(int)).all()

    def _convert_float(self):
        for dtype in self.available_float_dtypes:
            dtype_mn, dtype_mx = self._get_dtype_mn_mx(dtype)
            if self.mn >= dtype_mn and self.mx <= dtype_mx:
                self.series = self.series.astype(dtype)
                break

    def _convert_int(self):
        has_nan = self._is_contain_nan()
        has_negative = self._is_contain_negative()

        if has_nan:
            dtypes = self.available_nullable_int_dtypes
        elif not has_negative:
            dtypes = self.available_uint_dtypes
        else:
            dtypes = self.available_int_dtypes
        
        for dtype in dtypes:
            dtype_mn, dtype_mx = self._get_dtype_mn_mx(dtype)
            if self.mn >= dtype_mn and self.mx <= dtype_mx:
                self.series = self.series.astype(dtype)
                break

    def _is_contain_nan(self):
        return self.series.isnull().any()

    def _is_contain_negative(self):
        return (self.series < 0).any()
    
