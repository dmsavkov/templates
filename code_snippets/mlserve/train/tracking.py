import subprocess
import time
import webbrowser
from pathlib import Path
import os
import mlflow
from mlserve.config.experiment_manager import ExperimentConfigManager
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from omegaconf import OmegaConf
import mlflow
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Union
import mlflow

import mlflow
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Union
from functools import partial

class RawTracker:
    # NOTE: Largely coupled to run_cv output structure.

    @staticmethod
    def dump(config: ExperimentConfigManager, results: dict[str, Any], output_dir: str | Path):
        config_dict = config.get()
        
        params = {}
        for v in config_dict.values():
            if isinstance(v, dict):
                # Basically not dicts are only temprorary values. In our case - list of metric names. 
                params.update(v)
        
        value = {
            "metrics": results['metrics'],
            "oof": results['output']['oof'],
            "test_preds": results['output']['test_preds'],
            "params": params
        }
    
        with open(Path(output_dir)/ f"{config_dict['mlflow']['run_name']}.npz", 'wb') as f:
            np.savez_compressed(
                f,
                **value
            )

    @staticmethod
    def process(path: Path, oof_path: Path, test_path: Path):
        '''
        Unpack and log results to MLflow from a given .npz file.
        '''
        data = np.load(path, allow_pickle=True)
        mlflow.set_experiment(data['params'].item()['mlflow']['experiment_name'])

        with mlflow.start_run(run_name=data['params'].item()['mlflow']['run_name']):
            mlflow.log_metrics({f"{k}_score": v['score'] for k, v in data['metrics'].item().items()})
            mlflow.log_metrics({f"{k}_std": v['std'] for k, v in data['metrics'].item().items()})
            mlflow.log_params(data['params'].item())
            
            oof_path = Path(oof_path) / (data['params'].item()['mlflow']['run_name'] + '.parquet')
            test_path = Path(test_path) / (data['params'].item()['mlflow']['run_name'] + '.parquet')

            pd.DataFrame({ 'oof': data['oof'] }).to_parquet(oof_path, index=False)
            pd.DataFrame({ 'test_preds': data['test_preds'] }).to_parquet(test_path, index=False)

            mlflow.log_params({
                'oof_path': str(oof_path),
                'test_path': str(test_path)
            })

class MLflowUI:
    """Helper for managing the MLflow UI."""
    
    _mlflow_process = None
    
    @classmethod
    def launch(cls, tracking_uri: Path, port: int = 5000):
        """Launch MLflow UI in browser."""
        # Kill any existing MLflow UI first
        cls.kill(port)
        time.sleep(1)
        
        # Start new MLflow UI
        cmd = f"mlflow ui --backend-store-uri file:///{tracking_uri} --port {port}"
        cls._mlflow_process = subprocess.Popen(
            cmd, 
            shell=True,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )
        time.sleep(3)
        
        url = f"http://localhost:{port}"
        webbrowser.open(url)
        print(f"✓ MLflow UI: {url}")
        print(f"  PID: {cls._mlflow_process.pid}")
        print(f"  To stop: MLflowUI.kill({port})")
        
        return cls._mlflow_process
    
    @classmethod
    def kill(cls, port: int = 5000):
        """Kill MLflow UI process."""
        if cls._mlflow_process is not None:
            try:
                cls._mlflow_process.terminate()
                cls._mlflow_process.wait(timeout=2)
                print(f"✓ Killed MLflow process (PID: {cls._mlflow_process.pid})")
                cls._mlflow_process = None
                return True
            except Exception:
                pass
        
        # Try killing by port (Windows specific)
        try:
            subprocess.run(f"taskkill /F /PID $(netstat -ano | findstr :{port} | findstr LISTENING | awk '{{print $5}}')", 
                           shell=True, check=False)
            print(f"✓ Killed MLflow process on port {port}")
            return True
        except Exception:
            print(f"⚠ Could not kill MLflow process on port {port}")
            return False