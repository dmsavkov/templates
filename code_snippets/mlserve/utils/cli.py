import subprocess
import sys

def run_python_file(path, *args, **kwargs):
    """
    Runs a Python file at the given path with optional command-line arguments and subprocess options.
    
    Args:
        path (str): Path to the Python file to run.
        *args: Additional command-line arguments to pass to the script.
        **kwargs: Keyword arguments passed to subprocess.run (e.g., check=True, capture_output=True).
    """
    cmd = [sys.executable, path] + list(args)
    print("Running has been started. Command:", " ".join(cmd))
    subprocess.run(cmd, **kwargs)
    print("Running has been finished.")

