from omegaconf import OmegaConf
import pathlib

def load_default_exp_config():
    return OmegaConf.load(pathlib.Path("default_exp_cfg.yaml"))
