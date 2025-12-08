'''
- Proj root is fixed to the workdir train.py script is in.
'''

from pathlib import Path
import sys

from mlserve.evaluation.experiment import run_cv
from mlserve.utils.scikit_dispatchers import METRICS_DISPATCHER
from mlserve.config.experiment_manager import ExperimentConfigManager
from mlserve.train.tracking import RawTracker
from mlserve.data.fileio import FilePathInOut

def train(config):
    params = config['params']

    model = FilePathInOut.load(params['model_path'])
    train_df = FilePathInOut.load(params['train_path'])
    test_df = FilePathInOut.load(params['test_path'])
    cv = FilePathInOut.load(params['validation_path'])

    X = train_df.drop(columns=[config['meta']['target_column']])
    y = train_df[config['meta']['target_column']]

    metric_fns = []
    for name in config['metrics']:
        fn = METRICS_DISPATCHER.get(name)
        if fn is None:
            raise ValueError(f"Metric {name} not recognized.")
        metric_fns.append(fn)

    res = run_cv(X, y, test_df, model, cv, metric_fns)

    metrics = {
        name: res[fn.__name__]
        for name, fn in zip(config['metrics'], metric_fns)
    }

    return {
        "metrics": metrics,
        "output": {
            "oof": res["oof"],
            "test_preds": res["test_preds"],
        },
    }


def main(config_path=None, output_dir=None):
    if config_path is None:
        if len(sys.argv) > 1:
            config_path = sys.argv[1]
        else:
            raise ValueError("Configuration path must be provided as an argument or parameter.")
    
    if output_dir is None:
        if len(sys.argv) > 2:
            output_dir = sys.argv[2]
        else:
            output_dir = Path("__file__").parent / "output/unprocessed_template"
    
    manager = ExperimentConfigManager(
        cfg_path=config_path,
        proj_root=Path("__file__").parent, 
        verbose=1
    )
    assert manager.is_valid(), "Configuration is not valid."
    print("Configuration loaded and verified successfully.")

    print("Starting training...")
    resutls = train(manager.get())

    print("Training completed. Saving results...")
    RawTracker.dump(manager, resutls, output_dir=output_dir)

    print("Results saved successfully.")
    

if __name__ == "__main__":
    main()
