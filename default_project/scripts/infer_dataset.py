RAW_DATA_DIR = 
INTERIM_DATA_DIR = 

from mlserve.data.fileio import FilePathInOut
from mlserve.features.dtypes import ConvertDtypeNumber

train = FilePathInOut.load(RAW_DATA_DIR / 'train.csv')
test = FilePathInOut.load(RAW_DATA_DIR / 'test.csv')
orig = FilePathInOut.load(RAW_DATA_DIR / '.csv')

train = train.set_index('id')
test = test.set_index('id')

# Memory before
print("=== BEFORE ===")
print(f"Train: {train.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"Test: {test.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"Orig: {orig.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

def convert_dtypes(df):
    """Convert numeric, object->category, binary->bool."""
    # Downcast numbers
    convert_num = ConvertDtypeNumber(columns=None)
    df = convert_num.fit_transform(df)
    
    for col in df.columns:
        # Binary columns to bool
        if df[col].nunique() == 2:
            df[col] = df[col].astype(bool)
        # Object columns to category
        elif df[col].dtype == 'object':
            df[col] = df[col].astype('category')
    
    return df

# Infer one by one
train_inf = convert_dtypes(train)
test_inf = convert_dtypes(test)
orig_inf = convert_dtypes(orig)

# Memory after
print("\n=== AFTER ===")
print(f"Train: {train_inf.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"Test: {test_inf.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
print(f"Orig: {orig_inf.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# Save
FilePathInOut.save(train_inf, INTERIM_DATA_DIR / "train.parquet")
FilePathInOut.save(test_inf, INTERIM_DATA_DIR / "test.parquet")
FilePathInOut.save(orig_inf, INTERIM_DATA_DIR / "orig.parquet")

print("\nSaved to interim/")