import optuna
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score
import time
import mlflow
from optuna_integration import MLflowCallback
from functools import partial

from .modeling import get_scoring_name, get_model_by_name, get_model_instance_module_name_without_suffix


class OptunaObjectiveModelByModuleName:
    def __init__(self, model_name, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    def _params_lightgbm(self, trial):
        """LightGBM optimization objective with focused hyperparameter space"""
        return {
            'objective': 'binary',
            'metric': 'auc',
            'verbosity': -1,
            'boosting_type': 'gbdt',
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'num_leaves': trial.suggest_int('num_leaves', 20, 150),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'random_state': self.kwargs.get('random_state', 42)
        }

    def _params_ensemble_forest(self, trial):
        """RandomForest optimization objective with minimal hyperparameter space"""
        return {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 25),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'random_state': self.kwargs.get('random_state', 42)
        }
    
    def _params_xgboost(self, trial):
        """XGBoost optimization objective with focused hyperparameter space"""
        return {
            'objective': 'binary:logistic',
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 2.0),
            'random_state': self.kwargs.get('random_state', 42)
        }
    
    def get_objective_model(self, trial, model_name):
        try:
            # A bit hacky implementation. 
            # Getting module name because hypers are distributed based on it.
            # Not separating hypers per model because they are usually 
            # the same for entire family.
            model_module_name = get_model_instance_module_name_without_suffix(
                get_model_by_name(model_name)
            )
            params = getattr(self, f"_params_{model_module_name}")(trial)

            return get_model_by_name(model_name, **params, eval_set=self.kwargs.get('eval_set', None))
        except AttributeError:
            raise ValueError(f"Unsupported model type for optimization: {model_name}")

# get model, get aprams, do logging, init eval sets, optimization logs???, callback
class OptunaOptWrapper:
    def __init__(self, train, target_col, scoring, direction, val=None, 
                 n_trials=100, mlflow_logging=True,
                 inner_cv: int | None = 5, rseed=42, **kwargs):
        """
        Fast and robust hyperparameter optimization framework.
        
        Parameters:
        -----------
        train_data : DataFrame
            Training data with features and target
        target_col : str
            Name of the target column
        models_dir : Path
            Directory to save optimized models
        n_trials : int
            Number of optimization trials
        cv : int
            Number of cross-validation folds
        """
        self.X = train.drop(columns=target_col)
        self.y = train[target_col]
        if val is not None:
            self.val_X = val.drop(columns=target_col)
            self.val_y = val[target_col]
            self.eval_sets = [(self.val_X, self.val_y)]
        else:
            self.val_X, self.val_y = None, None
            self.eval_sets = None

        self.rseed = rseed
        self.mlflow_logging = mlflow_logging

        self.n_trials = n_trials
        self.cv = inner_cv
        self.scoring = scoring
        self.direction = direction
        self.kwargs = kwargs

    def objective(self, trial, model_name):
        obj_wrapper = OptunaObjectiveModelByModuleName(model_name, random_state=self.rseed, eval_set=self.eval_sets)
        model = obj_wrapper.get_objective_model(trial, model_name)
        
        if self.cv is not None and self.cv <= 1:
            model.fit(self.X, self.y)
            scorer = get_scorer(self.scoring)
            score = scorer(model, self.X, self.y)
            return score
        else:
            scores = cross_val_score(model, self.X, self.y, cv=self.cv, scoring=self.scoring)
            return scores.mean()
        
    def _init_callbacks(self):
        callbacks = []
        if self.mlflow_logging:
            exp_name = self.kwargs.get('mlflow_experiment_name', 'Optuna_Optimization')
            mlflow.set_experiment(exp_name)
            tracking_uri = self.kwargs.get(
                'mlflow_tracking_uri', mlflow.get_tracking_uri())
            
            callbacks.append(MLflowCallback(
                tracking_uri=tracking_uri,
                metric_name=get_scoring_name(self.scoring)
            ))

        return callbacks
    
    def optimize_model(self, model_name='lightgbm'):
        """Run optimization for the specified model type"""
        start_time = time.time()
        print(f"Starting {model_name} optimization...")

        callbacks = self._init_callbacks()
        study = optuna.create_study(direction=self.direction)
        final_objective = partial(self.objective, model_name=model_name)
        study.optimize(final_objective, 
                       n_trials=self.n_trials, callbacks=callbacks)
        
        best_params = study.best_params
        best_model = get_model_by_name(model_name, **best_params)
        best_model.fit(self.X, self.y)

        elapsed_time = time.time() - start_time
        print(f"{model_name} optimization completed in {elapsed_time:.2f} seconds")
        print(f"Best score: {study.best_value:.6f}")
        print(f"Best parameters: {best_params}")

        
        tech_params = {
            'n_trials': self.n_trials,
            'cv_folds': self.cv,
            'random_state': self.rseed,
            'eval_set_used': self.eval_sets is not None,
            'elapsed_time': elapsed_time
        }

        return_params = {model_name: {
            'model': best_model,
            'score': study.best_value,
            'params': best_params,
            'tech_params': tech_params
        }}

        return 
