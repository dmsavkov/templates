import subprocess
from pathlib import Path


class KaggleHelper:
    @classmethod
    def submit(cls, competition_id, path, message=None):
        if message is None:
            message = Path(path).stem

        command = f"kaggle competitions submit -c {competition_id} -f {path} -m '{message}'"
        subprocess.run(command, shell=True, check=True)