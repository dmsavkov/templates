from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import clone

def make_coltrans_pipe(model, num_steps=None, cat_steps=None, num_cols=None, cat_cols=None):
    """Fast pipeline builder. Pass list of (name, transformer) tuples or single transformer."""
    transformers = []
    
    if num_steps:
        num_pipe = Pipeline(num_steps) if isinstance(num_steps, list) else num_steps
        transformers.append(('num', num_pipe, num_cols))
    
    if cat_steps:
        cat_pipe = Pipeline(cat_steps) if isinstance(cat_steps, list) else cat_steps
        transformers.append(('cat', cat_pipe, cat_cols))
    
    if not transformers:
        return clone(model)
    
    return Pipeline([
        ('ctr', ColumnTransformer(transformers, remainder='passthrough').set_output(transform='pandas')),
        ('model', clone(model))
    ])