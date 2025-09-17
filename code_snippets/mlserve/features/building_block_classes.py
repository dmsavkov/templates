from ..utils.common import get_obj_features

class SeparateDfFeatures:
    def __init__(self, df) -> None:
        # Not using sets to preserve the order of columns.
        self.categorical_features = df.select_dtypes(['category']).columns.tolist()
        self.boolean_features = df.select_dtypes(['bool']).columns.tolist()
        self.object_features = get_obj_features(df)
        self.continuous_features = [c for c in df.columns if 
                            c not in self.categorical_features and c not in self.boolean_features]
        self.numeric_features = [c for c in df.columns if 
                            c not in self.object_features and c not in self.boolean_features]
        
