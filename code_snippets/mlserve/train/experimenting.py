from sklearn.model_selection import cross_validate, KFold
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
import mlflow
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from typing import Any, Dict, Optional
import subprocess
import time
import webbrowser


class MLflowExperimentTracker:
    """Clean experiment tracker with MLflow integration."""
    
    def __init__(self, config, experiment_name: str, tracking_uri: Path):
        """
        Initialize tracker.
        
        Args:
            config: OmegaConf config object
            experiment_name: Name of MLflow experiment
            tracking_uri: Path to MLflow tracking directory
        """
        self.config = config
        self.experiment_name = experiment_name
        
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(f"file:///{tracking_uri}")
        mlflow.set_experiment(experiment_name)
        
    def run_experiment(
        self, 
        model, 
        X_train, 
        y_train, 
        X_val, 
        y_val, 
        X_test,
        cv_splits: int = 10
    ) -> Dict[str, Any]:
        """
        Run complete experiment: CV → Train → Eval → Predict.
        
        Returns:
            Dictionary with model, metrics, and predictions
        """
        cv = KFold(n_splits=cv_splits, shuffle=True, random_state=self.config.random_state)
        cv_metrics = self._cross_validate(model, X_train, y_train, cv)
        
        model.fit(X_train, y_train)
        val_metrics = self._evaluate(model, X_val, y_val)
        test_preds = model.predict(X_test)
        
        return {
            'model': model,
            'cv_metrics': cv_metrics,
            'val_metrics': val_metrics,
            'test_predictions': test_preds,
            'features': X_train.columns.tolist(),
            'cv_splits': cv_splits
        }
    
    def log_experiment(
        self, 
        results: Dict[str, Any],
        sample_submission: pd.DataFrame,
        target_col: str,
        submissions_dir: Path,
        run_name: str = "experiment"
    ) -> str:
        """
        Log experiment to MLflow.
        
        Returns:
            MLflow run_id
        """

        with mlflow.start_run(run_name=run_name) as run:
            self._log_params(results)
            self._log_metrics(results)
            
            self._log_feature_importance(results['model'], results['features'], run_name)
            self._log_submission(
                results['test_predictions'], 
                sample_submission, 
                target_col, 
                run_name, 
                submissions_dir
            )
            
            cv_r2 = results['cv_metrics']['r2_mean']
            val_r2 = results['val_metrics']['r2']
            print(f"✓ {run_name} | CV R²: {cv_r2:.4f} | Val R²: {val_r2:.4f}")
            
            return run.info.run_id
    
    def run_and_log(
        self,
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        sample_submission,
        target_col,
        submissions_dir,
        run_name, 
        cv_splits=10
    ) -> tuple[Dict[str, Any], str]:
        """Convenience method: run experiment and log to MLflow."""
        results = self.run_experiment(
            model, X_train, y_train, X_val, y_val, X_test, cv_splits
        )
        run_id = self.log_experiment(
            results, sample_submission, target_col, submissions_dir, run_name
        )
        return results, run_id
    
    # ========== Private Methods ==========
    
    def _cross_validate(self, model, X, y, cv):
        """Run cross-validation."""
        scoring = {
            'r2': make_scorer(r2_score),
            'mse': make_scorer(mean_squared_error, greater_is_better=False)
        }
        
        cv_results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )
        
        return {
            'r2_mean': float(cv_results['test_r2'].mean()),
            'r2_std': float(cv_results['test_r2'].std()),
            'mse_mean': float(-cv_results['test_mse'].mean()),
            'mse_std': float(cv_results['test_mse'].std())
        }
    
    def _evaluate(self, model, X_val, y_val):
        """Evaluate on validation set."""
        y_pred = model.predict(X_val)
        return {
            'r2': float(r2_score(y_val, y_pred)),
            'mse': float(mean_squared_error(y_val, y_pred))
        }
    
    def _log_params(self, results):
        """Log all parameters."""
        # Model params
        mlflow.log_param("model.family", results['model'].__class__.__name__)
        
        # Model hyperparameters (flatten nested dicts)
        for key, value in self._flatten_dict(results['model'].get_params()).items():
            mlflow.log_param(f"model.{key}", str(value)[:250])
        
        # Features
        mlflow.log_param("features.count", len(results['features']))
        mlflow.log_param("features.list", str(results['features'])[:250])
        
        # CV setup
        mlflow.log_param("cv.splits", results['cv_splits'])
        mlflow.log_param("random_state", self.config.random_state)
    
    def _log_metrics(self, results):
        """Log all metrics."""
        cv = results['cv_metrics']
        val = results['val_metrics']
        
        mlflow.log_metrics({
            "cv.r2.mean": cv['r2_mean'],
            "cv.r2.std": cv['r2_std'],
            "cv.mse.mean": cv['mse_mean'],
            "cv.mse.std": cv['mse_std'],
            "val.r2": val['r2'],
            "val.mse": val['mse']
        })
    
    def _log_feature_importance(self, model, features, run_name):
        """Log feature importance plot."""
        if not hasattr(model, 'feature_importances_'):
            return
        
        fig, ax = plt.subplots(figsize=(10, 6))
        importances = pd.Series(model.feature_importances_, index=features)
        importances.nlargest(20).plot(kind='barh', ax=ax)
        ax.set_title(f"{run_name} - Top 20 Features")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        
        mlflow.log_figure(fig, "feature_importance.png")
        plt.close(fig)
    
    def _log_submission(self, predictions, sample_submission, target_col, run_name, submissions_dir):
        """Save and log submission file."""
        submission = sample_submission.copy()
        submission[target_col] = predictions
        
        submission_path = submissions_dir / f'{run_name}.csv'
        submission.to_csv(submission_path, index=False)

        # mlflow.log_artifact(str(submission_path), "submissions")

    @staticmethod
    def _flatten_dict(d, parent_key='', sep='.'):
        """Flatten nested dictionary."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(MLflowExperimentTracker._flatten_dict(v, new_key, sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    @staticmethod
    def launch_ui(tracking_uri: Path, port: int = 5000):
        """Launch MLflow UI in browser."""
        MLflowExperimentTracker._kill_process_on_port(port)
        time.sleep(1)
        
        cmd = f"mlflow ui --backend-store-uri file:///{tracking_uri} --port {port}"
        subprocess.Popen(cmd, shell=True)
        time.sleep(3)
        
        url = f"http://localhost:{port}"
        webbrowser.open(url)
        print(f"✓ MLflow UI: {url}")
    
    @staticmethod
    def _kill_process_on_port(port: int):
        """Kill process using specified port."""
        try:
            result = subprocess.run(
                f'netstat -ano | findstr :{port}',
                shell=True,
                capture_output=True,
                text=True
            )
            
            if result.stdout:
                for line in result.stdout.strip().split('\n'):
                    if 'LISTENING' in line:
                        pid = line.strip().split()[-1]
                        subprocess.run(f'taskkill /F /PID {pid}', shell=True, capture_output=True)
                        print(f"✓ Killed process on port {port} (PID: {pid})")
        except Exception as e:
            pass  # Silently fail if no process found