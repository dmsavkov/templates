from pathlib import Path
from dotenv import load_dotenv

PROJ_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJ_ROOT / ".env")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

OUTPUT_DIR = PROJ_ROOT / "output"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
MODELS_DIR = OUTPUT_DIR / "models"

PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
OOFS_DIR = OUTPUT_DIR / "oofs"
SUBMISSIONS_DIR = OUTPUT_DIR / "submissions"
UNPROCESSED_TEMPLATE_OUTPUTS_DIR = OUTPUT_DIR / "unprocessed_template"

SCRIPTS_DIR = PROJ_ROOT / "scripts"
NOTEBOOKS_DIR = PROJ_ROOT / "notebooks"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ANALYSES_DIR = REPORTS_DIR / "analyses"

CONFIG_DIR = PROJ_ROOT / "config"
BASE_CONFIG_DIR = CONFIG_DIR / "base"
META_CONFIG_PATH = BASE_CONFIG_DIR / "meta.yaml"
BASE_EXPERIMENT_PATH = BASE_CONFIG_DIR / "base_experiment.yaml"

MLFLOW_DIR = PROJ_ROOT / "mlflow"
MLARTIFACTS = MLFLOW_DIR / "mlruns"
MLFLOW_DB = MLFLOW_DIR / "mlflow.db"

TRAIN_PATH = PROJ_ROOT / "train.py"
