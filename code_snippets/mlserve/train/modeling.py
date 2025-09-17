MODELS_WITH_EVAL_SET = ['lgbmregressor', 'lgbmclassifier', 'xgbregressor', 'xgbclassifier']

def get_model_by_name(model_name: str, **kwargs):
    from lightgbm import LGBMRegressor, LGBMClassifier
    from xgboost import XGBRegressor, XGBClassifier
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.svm import SVR, SVC

    if kwargs.get('eval_set') and model_name.lower() not in MODELS_WITH_EVAL_SET:
        kwargs.pop('eval_set')

    model_name = model_name.lower()

    match model_name:
        case 'lgbmregressor':
            return LGBMRegressor(**kwargs)
        case 'lgbmclassifier':
            return LGBMClassifier(**kwargs)
        case 'xgbregressor':
            return XGBRegressor(**kwargs)
        case 'xgbclassifier':
            return XGBClassifier(**kwargs)
        case 'randomforestregressor':
            return RandomForestRegressor(**kwargs)
        case 'randomforestclassifier':
            return RandomForestClassifier(**kwargs)
        case 'linearregression':
            return LinearRegression(**kwargs)
        case 'logisticregression':
            return LogisticRegression(**kwargs)
        case 'decisiontreeregressor':
            return DecisionTreeRegressor(**kwargs)
        case 'decisiontreeclassifier':
            return DecisionTreeClassifier(**kwargs)
        case 'svr':
            return SVR(**kwargs)
        case 'svc':
            return SVC(**kwargs)
        case _:
            raise ValueError(f"Unsupported model name: {model_name}")

def get_scoring_name(scoring):
    if isinstance(scoring, str):
        return scoring
    elif callable(scoring):
        return scoring.__name__
    else:
        raise ValueError("Scoring must be a string or a callable function.")

def get_model_instance_name(model):
    return model.__class__.__name__.lower()

def get_model_instance_module_name(model):
    return model.__class__.__module__.lower()

def get_model_instance_module_name_without_suffix(model):
    """Strip suffixes like '._' or '.core' from module names."""
    module_name = get_model_instance_module_name(model)
    for suffix in ['._', '.core', '.sklearn']:
        prefix = suffix[1:] +'.'
        
        if module_name.endswith(suffix):
            module_name = module_name[: -len(suffix)]
        elif module_name.startswith(prefix):
            module_name = module_name[len(prefix):]

    module_name = module_name.replace('.', '')
    return module_name
