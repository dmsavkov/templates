import mlflow
from .modeling import get_model_instance_name, get_model_instance_module_name


class MLflowModelLogger:
    def __init__(self, artifact_path=None, experiment_id_or_name=None) -> None:
        self.artifact_path = artifact_path
        self.experiment = experiment_id_or_name
        self._setup()

    def _setup(self):
        if self.experiment:
            mlflow.set_experiment(self.experiment)
        else:
            mlflow.set_experiment("default")

    def _log_model_to_mlflow_by_module(self, model, registered_model_name=None):
        model_module = get_model_instance_module_name(model)
        model_name = get_model_instance_name(model)
        
        # Model cannot be specified because key differs per mlflow handler.
        mlflow_params = {} # {'artifact_path': self.artifact_path, 'registered_model_name': registered_model_name}

        print(f'Logging {model_name} from module {model_module} with params {mlflow_params} to MLflow...')

        if 'lightgbm' in model_module:
            mlflow.lightgbm.log_model(model, **mlflow_params)

        elif 'xgboost' in model_module:
            mlflow.xgboost.log_model(model, **mlflow_params)

        elif 'sklearn' in model_module:
            mlflow.sklearn.log_model(model, **mlflow_params)

        else:
            # Default to pyfunc for unsupported model types
            mlflow.pyfunc.log_model(model, **mlflow_params)
            print(f"Logged generic model: {model_name}")
            return 1

        print(f"Logged {model_module} model: {model_name}")
        return 1
    
    def log(self, params, metrics, model, run_name=None):
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            mlflow.log_metrics(metrics)
            self._log_model_to_mlflow_by_module(model)