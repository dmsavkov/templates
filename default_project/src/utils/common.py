import cloudpickle
from pathlib import Path
from ..config.paths import ARTIFACTS_DIR

def save_artifact(data, name):
    path = ARTIFACTS_DIR / f"{name}.pkl"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:
        cloudpickle.dump(data, f)