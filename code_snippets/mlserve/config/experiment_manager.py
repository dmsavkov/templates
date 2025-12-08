from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import List, Optional
from pathlib import Path
from omegaconf import OmegaConf

class MetaConfig(BaseModel):
    target_column: str
    device: str = "cpu"  
    n_jobs_global: Optional[int] = 8
    random_state_global: int = 42

    @field_validator('device')
    def validate_device(cls, v):
        allowed_devices = ['cpu', 'cuda']
        if v not in allowed_devices:
            raise ValueError(f"Device must be one of {allowed_devices}")
        return v

class MlflowConfig(BaseModel):
    experiment_name: str
    run_name: str
    description: Optional[str] = ""

class ParamsConfig(BaseModel):
    train_path: Path
    test_path: Path
    validation_path: Path
    model_path: Path

class ExperimentConfig(BaseModel):
    meta: MetaConfig
    mlflow: MlflowConfig
    params: ParamsConfig
    metrics: List[str]


class ExperimentConfigManager:
    def __init__(self, cfg_path: str | Path = None, proj_root: None | str | Path =None,
                 pydantic_validation_cfg=ExperimentConfig, verbose=1) -> None:
        '''
        Docstring for __init__
        
        :param self: Description
        :param cfg_path: Description
        :type cfg_path: str | Path
        :param proj_root: Description
        :type proj_root: None | str | Path
        :param pydantic_validation_cfg: Description
        :param verbose: Description

        Config is only validated during getting and saving. During intermediate steps,
        the config may be invalid!
        '''
        
        self.proj_root = Path(proj_root).absolute() if proj_root else None
        self.config = OmegaConf.load(Path(cfg_path)) if cfg_path else None
        self.__validate = lambda: pydantic_validation_cfg(
            **OmegaConf.to_container(self.config, resolve=True)
        )
        self.verbose = verbose

        print("ExperimentConfigManager initialized. The project root is set to:", self.proj_root)

    def save(self, save_path: str | Path):
        self.__update()
        OmegaConf.save(self.config, Path(save_path))

    # TODO: ARGUMENT OR A SEPRATE FUNCTION?
    def get(self):
        self.__update()
        return OmegaConf.to_container(self.config, resolve=True)
    
    def is_valid(self):
        try:
            self.__update()
            return True
        except ValidationError:
            return False

    # Having all these arguments is probably more obscure than helpful, but idc.
    # Moreover I create one more dependency on the hierarchy of the config file.
    def set(self, params: dict = {}, experiment_name: str = None, description: str = None, model_path: str | Path = None,
            train_path: str | Path = None, test_path: str | Path = None, validation_path: str | Path = None):
        
        self.config = OmegaConf.merge(self.config, OmegaConf.create(params))
        
        if experiment_name:
            self.config.mlflow.experiment_name = experiment_name
        if description:
            self.config.mlflow.description = description
        if model_path:
            self.config.params.model_path = str(model_path)
        if train_path:
            self.config.params.train_path = str(train_path)
        if test_path:
            self.config.params.test_path = str(test_path)
        if validation_path:
            self.config.params.validation_path = str(validation_path)

    def __update(self):
        self.__convert_paths()
        self.__set_run_name()
        self.__validate()

    def __set_run_name(self):
        if not self.config.mlflow.run_name:
            names = [
                self.config.mlflow.experiment_name,
                self.config.params.model_path.stem,
                self.config.params.train_path.stem,
                self.config.params.validation_path.stem,
            ]
            self.config.mlflow.run_name = "__".join([str(name) for name in names if name != ""])

    def __convert_paths(self):
        
        def convert_path(path: str | Path) -> Path:
            path = Path(path)
            
            if self.proj_root:
                abs_path = path.absolute()
                without_root_dir = self.proj_root.parent

                if abs_path.is_relative_to(self.proj_root):
                    assert abs_path.exists(), f"Path {path} does not exist."
                    rel_path = abs_path.relative_to(self.proj_root)
                    # TODO: is it incentive to create and keep print statements?
                    #print(f"Converted to a relative path {rel_path}. ")

                elif abs_path.is_relative_to(without_root_dir): 
                    # have been cut to a relative version
                    # but simply abs path doens't work because .. translated wrongly
                    rel_path = path
                
                else:
                    raise ValueError(f"Path {path} is not relative to project root {self.proj_root}")
                
                path = rel_path

            return path
        
        self.config.params.train_path = convert_path(self.config.params.train_path)
        self.config.params.test_path = convert_path(self.config.params.test_path)
        self.config.params.model_path = convert_path(self.config.params.model_path)
        self.config.params.validation_path = convert_path(self.config.params.validation_path)


def test_experiment_config():
    proj_root = Path("__file__").absolute().parent / "default_project"
    base_exp = proj_root / "config" / "base" / "base_experiment.yaml"
    
    assert proj_root.exists(), f"Project root {proj_root} does not exist."
    assert base_exp.exists(), f"Base experiment config {base_exp} does not exist."

    manager = ExperimentConfigManager(cfg_path=base_exp, proj_root=proj_root, verbose=1)
    manager.set(
        params={
            'meta': {
                'target_column': 'label',
            },
            'params': {
                'model_path': 'default_project/models/test_model.py'
            }
        },
        experiment_name="baseline",
        model_path="default_project/models/test_model.py",
        train_path="default_project/data/train.csv",
        test_path="default_project/data/test.csv",
        validation_path="default_project/data/val.csv"
    )
    
    # COMMENT OUT ```assert path.exists(), f"Path {path} does not exist."``` FOR DEBUGGING

    cfg = manager.get()
    assert cfg['mlflow']['experiment_name'] == "baseline"
    assert cfg['params']['train_path'] == Path("data") / "train.csv"
    assert cfg['params']['model_path'] == Path("models") / "test_model.py"
    assert cfg['params']['test_path'] == Path("data") / "test.csv"
    assert cfg['params']['validation_path'] == Path("data") / "val.csv"

    print("Run name:", cfg['mlflow']['run_name'])

    assert manager.is_valid(), "Configuration is not valid."
if __name__ == "__main__":
    test_experiment_config()