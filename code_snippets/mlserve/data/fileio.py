import os
from pathlib import Path
import pickle
import cloudpickle
from typing import Any, Callable
from functools import partial
from shutil import copy2
import pandas as pd
import numpy as np
import joblib
import omegaconf

class FilePathInOut:
    @staticmethod
    def save(obj: Any, path: Path) -> None:
        def raise_unsupported(expected_types: str):
            raise ValueError(f"Unsupported instance for: {path.suffix}. Expected types: {expected_types}. ")
        
        match path.suffix:
            case '.joblib':
                joblib.dump(obj, path)
            case '.pkl':
                with open(path, 'wb') as f:
                    pickle.dump(obj, f)
            case '.cpkl':
                with open(path, 'wb') as f:
                    cloudpickle.dump(obj, f)
            case '.csv':
                if isinstance(obj, pd.DataFrame):
                    obj.to_csv(path, index=False)
                else:
                    raise_unsupported("pd.DataFrame")
            case '.parquet':
                if isinstance(obj, pd.DataFrame):
                    obj.to_parquet(path)
                else:
                    raise_unsupported("pd.DataFrame")
            case '.npy':
                if isinstance(obj, np.ndarray):
                    np.save(path, obj)
                else:
                    raise_unsupported("np.ndarray")
            case '.npz':
                if isinstance(obj, np.ndarray):
                    np.savez(path, obj)
                else:
                    raise_unsupported("np.ndarray")
            case '.yaml' | '.yml':
                if isinstance(obj, omegaconf.DictConfig) or isinstance(obj, dict):
                    with open(path, 'w') as f:
                        omegaconf.OmegaConf.save(config=obj, f=f.name)
                else:
                    raise_unsupported("omegaconf.DictConfig or dict")
            case _:
                raise_unsupported("supported file types")

        print(f"Saved object to {path}")
    
    @staticmethod
    def load(path: Path) -> Any:
        match path.suffix:
            case '.joblib':
                return joblib.load(path)
            case '.pkl':
                with open(path, 'rb') as f:
                    return pickle.load(f)
            case '.cpkl':
                with open(path, 'rb') as f:
                    return cloudpickle.load(f)
            case '.csv':
                return pd.read_csv(path)
            case '.parquet':
                return pd.read_parquet(path)
            case '.npy':
                return np.load(path)
            case '.npz':
                return np.load(path)
            case '.yaml' | '.yml':
                return omegaconf.OmegaConf.load(path)
            case _:
                raise ValueError(f"Unsupported file extension: {path.suffix}")
            
        print(f"Loaded object from {path}")

# TODO: untested. Probalby useless
class TraverseDictFileAdapter:
    def __init__(self, dictionary: dict[str, Any], dest_dir: Path | str):
        self.dictionary = dictionary
        self.dest_dir = Path(dest_dir)

    def change_root(self, local_root: str) -> dict[str, Any]:
        """
        Replace local root path with new root + local pathname in all paths of the dictionary.
        """
        local_path = Path(local_root).resolve()
        new_path = self.dest_dir

        def convert(val_path: Path) -> Any:
            if val_path.is_relative_to(local_path):
                return str(new_path / val_path.name)
            return str(val_path)

        return self._traverse_dict_paths(self.dictionary, convert)

    def copy_files(self):
        '''Copies all files from dict to the specified destination directory.'''
        copy_file_cur = partial(self._copy_file)
        return self._traverse_dict_paths(self.dictionary, copy_file_cur)

    def _traverse_dict_paths(self, value: Any, apply_to_val_path: Callable[[Any], Any]) -> Any:
        if isinstance(value, dict):
            return {k: self._traverse_dict_paths(v, apply_to_val_path) for k, v in value.items()}
        elif isinstance(value, list):
            return [self._traverse_dict_paths(item, apply_to_val_path) for item in value]
        elif isinstance(value, str):
            # Skip string config values.
            if '/' not in value and '\\' not in value:
                return value
            
            val_path = Path(value).resolve()
            value = apply_to_val_path(val_path)
        
        return value

    def _copy_file(self, val_path: Path) -> Path:
        dest_path = self.dest_dir / val_path.name
        if dest_path.exists():
            print(f"File {dest_path} already exists. Skipping copy.")
            return dest_path
        
        copy2(val_path, dest_path)
        return dest_path


def test_fileio():
    data = {'a': 1, 'b': [1, 2, 3], 'c': pd.DataFrame({'x': [1, 2], 'y': [3, 4]}), 'd': np.array([1, 2, 3])}

    def equal_data(x, key):
        match key:
            case 'a':
                return lambda x: x == data['a']
            case 'b':
                return lambda x: x == data['b']
            case 'c':
                return lambda x: x.equals(data['c'])
            case 'd':
                return lambda x: np.array_equal(x, data['d'])
            
    
    test_configs = [
        {'data': data['a'], 'path': Path('test.pkl'), 'loader': lambda x: equal_data(x, 'a')},
        {'data': data['c'], 'path': Path('test.csv'), 'loader': lambda x: equal_data(x, 'c')},
        {'data': data['b'], 'path': Path('test.cpkl'), 'loader': lambda x: equal_data(x, 'b')},
        {'data': data['d'], 'path': Path('test.npy'), 'loader': lambda x: equal_data(x, 'd')},
        {'data': data['d'], 'path': Path('test.joblib'), 'loader': lambda x: equal_data(x, 'd')},
        {'data': data, 'path': Path('test.cpkl'), 'loader': lambda x: all(equal_data(x[k], k) for k in data.keys())},
        {'data': data, 'path': Path('test.joblib'), 'loader': lambda x: all(equal_data(x[k], k) for k in data.keys())},
    ]
    
    for config in test_configs:
        FilePathInOut.save(config['data'], config['path'])
        loaded = FilePathInOut.load(config['path'])
        assert config['loader'](loaded), f"Test failed for {config['path']}"
        os.remove(config['path'])
    
    print("All tests passed.")

if __name__ == "__main__":
    test_fileio()

