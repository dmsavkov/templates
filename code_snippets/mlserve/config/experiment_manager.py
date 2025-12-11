from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import List, Optional
from pathlib import Path
from omegaconf import OmegaConf
import os
from mlserve.utils.scikit_dispatchers import METRICS_DISPATCHER


class MetaConfig(BaseModel):
    target_column: str = Field(min_length=1)
    device: str = "cpu"
    n_jobs: Optional[int] = 8
    random_state: int = 42

    @field_validator("device")
    def validate_device(cls, v):
        allowed_devices = ["cpu", "cuda"]
        if v not in allowed_devices:
            raise ValueError(f"Device must be one of {allowed_devices}")
        return v


class MlflowConfig(BaseModel):
    experiment_name: str = Field(min_length=1)
    run_name: str = Field(min_length=1)
    description: Optional[str] = Field(default="")

class ParamsConfig(BaseModel):
    train_path: str = Field(min_length=1)
    test_path: str = Field(min_length=1)
    validation_path: str = Field(min_length=1)
    model_path: str = Field(min_length=1)


class ExperimentConfig(BaseModel):
    meta: MetaConfig
    mlflow: MlflowConfig
    params: ParamsConfig
    metrics: List[str] 

    @field_validator("metrics")
    def validate_metrics(cls, v):
        if len(v) == 0:
            raise ValueError("At least one metric must be specified.")

        invalid_metrics = [metric for metric in v if metric not in METRICS_DISPATCHER]
        if invalid_metrics:
            raise ValueError(
                f"Invalid metrics: {invalid_metrics}. Allowed metrics are: {list(METRICS_DISPATCHER.keys())}"
            )
        return v


class ExperimentConfigManager:
    """
    Immutable config preprocessing helper:
    - accepts a config object (OmegaConf/dict) instead of a file
    - validates schema and paths immediately
    - preprocesses paths and derives run name
    - exposes only get/save; no mutation workflow
    """

    def __init__(
        self,
        config: OmegaConf | dict,
        proj_root: None | str | Path = None,
        pydantic_validation_cfg=ExperimentConfig,
        verbose: int = 1,
    ) -> None:
        self.proj_root = Path(proj_root).absolute() if proj_root else None
        self.config = (
            config.copy() if isinstance(config, OmegaConf) else OmegaConf.create(config)
        )
        self.__validate_model = lambda cfg: pydantic_validation_cfg(
            **OmegaConf.to_container(cfg, resolve=True)
        )
        self.verbose = verbose

        self.__prepare_and_validate()
        # Keep OmegaConf immutable after preparation.
        OmegaConf.set_struct(self.config, True)
        OmegaConf.set_readonly(self.config, True)

    def get(self):
        return OmegaConf.to_container(self.config, resolve=True)

    def save(self, dir: str | Path):
        # Standardized saving with preprocessed paths and finalized run name.
        OmegaConf.save(self.config, Path(dir) / f"{self.get_run_name()}.yaml")

    def get_run_name(self) -> str:
        return self.config.mlflow.run_name

    def __prepare_and_validate(self):
        self.__normalize_paths()
        self.__set_run_name()
        self.__validate_model(self.config)

    def __set_run_name(self):
        run_name = getattr(self.config.mlflow, "run_name", None)
        if not run_name:
            names = [
                self.config.mlflow.experiment_name,
                Path(self.config.params.model_path).stem,
                Path(self.config.params.train_path).stem,
                Path(self.config.params.validation_path).stem,
            ]
            self.config.mlflow.run_name = "__".join(
                [str(name) for name in names if str(name) != ""]
            )

    def __normalize_paths(self):
        def normalize_path(path: str | Path) -> Path:
            path = Path(path)

            if self.proj_root:
                abs_path = path.absolute()

                if abs_path.is_relative_to(self.proj_root):
                    #assert abs_path.exists(), f"Path {path} does not exist."
                    rel_path = abs_path.relative_to(self.proj_root)

                else:
                    raise ValueError(
                        f"Path {path} is not relative to project root {self.proj_root}"
                    )

                path = rel_path

            return str(path)

        self.config.params.train_path = normalize_path(self.config.params.train_path)
        self.config.params.test_path = normalize_path(self.config.params.test_path)
        self.config.params.model_path = normalize_path(self.config.params.model_path)
        self.config.params.validation_path = normalize_path(
            self.config.params.validation_path
        )


def test_experiment_config():
    proj_root = Path("__file__").absolute().parent / "default_project"
    base_exp = proj_root / "config" / "base" / "base_experiment.yaml"

    assert proj_root.exists(), f"Project root {proj_root} does not exist."
    assert base_exp.exists(), f"Base experiment config {base_exp} does not exist."

    base_config = OmegaConf.load(base_exp)

    base_config.meta.target_column = "target"
    base_config.mlflow.experiment_name = "test_experiment"
    base_config.params.model_path = proj_root / "models" / "test_model.py"
    base_config.params.train_path = proj_root / "data" / "train.csv"
    base_config.params.test_path = proj_root / "data" / "test.csv"
    base_config.params.validation_path = proj_root / "data" / "val.csv"
    base_config.metrics = ["accuracy", "f1_score"]

    manager = ExperimentConfigManager(config=base_config, proj_root=proj_root, verbose=1)

    cfg = manager.get()

    assert cfg["meta"]["target_column"] == "target"
    assert cfg["meta"]["device"] == "cpu"
    assert cfg["meta"]["n_jobs"] == 8
    assert cfg["mlflow"]["experiment_name"] == base_config.mlflow.experiment_name
    assert cfg["params"]["train_path"] == str(Path("data/train.csv"))
    assert cfg["params"]["model_path"] == str(Path("models/test_model.py"))
    assert cfg["params"]["test_path"] == str(Path("data/test.csv"))
    assert cfg["params"]["validation_path"] == str(Path("data/val.csv"))
    assert cfg["metrics"] == ["accuracy", "f1_score"]
    assert manager.get_run_name() == "test_experiment__test_model__train__val"

    dir = proj_root / "config" / "experiments"
    path = dir / f"{manager.get_run_name()}.yaml"
    manager.save(dir)

    assert path.exists(), f"Saved config file {path} does not exist."
    os.remove(path)    
    assert not path.exists(), f"Failed to remove test config file {path}."

    print("ExperimentConfigManager test passed.")


if __name__ == "__main__":
    test_experiment_config()