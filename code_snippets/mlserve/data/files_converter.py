import os
import glob
import pathlib
from typing import Literal


class NotebookConverter:
    """
    Convert Jupyter notebooks to various formats using nbconvert.
    
    Supported formats: script (.py), markdown (.md), html, pdf, latex, rst, asciidoc
    """
    
    # Map format names to file extensions
    FORMAT_EXTENSIONS = {
        'script': '.py',
        'markdown': '.md',
        'html': '.html',
        'pdf': '.pdf',
        'latex': '.tex',
        'rst': '.rst',
        'asciidoc': '.asciidoc'
    }
    
    def __init__(self, output_format: str = 'script'):
        """
        Initialize converter with desired output format.
        
        Args:
            output_format: Target format (script, markdown, html, pdf, latex, rst, asciidoc)
        """
        if output_format not in self.FORMAT_EXTENSIONS:
            raise ValueError(f"Unsupported format. Choose from: {list(self.FORMAT_EXTENSIONS.keys())}")
        
        self.output_format = output_format
        self.output_extension = self.FORMAT_EXTENSIONS[output_format]
    
    def _to_path(self, path: str | pathlib.Path) -> pathlib.Path:
        """Convert string to Path if needed."""
        return pathlib.Path(path) if isinstance(path, str) else path
    
    def _convert_single_file(self, note_file: pathlib.Path, output_dir: pathlib.Path, overwrite: bool):
        """Convert a single notebook file."""
        output_dir.mkdir(exist_ok=True, parents=True)
        output_path = output_dir / note_file.with_suffix(self.output_extension).name
        
        if not overwrite and output_path.exists():
            print(f"File {output_path} already exists. Skipping.")
        else:
            cmd = f'jupyter nbconvert --to {self.output_format} --output-dir="{output_dir}" "{note_file}"'
            result = os.system(cmd)
            if result == 0:
                print(f"✓ Converted: {note_file.name} -> {output_path.name}")
            else:
                print(f"✗ Failed to convert: {note_file.name}")
    
    def convert(self, note_path: str | pathlib.Path, output_dir: str | pathlib.Path = None, 
                overwrite: bool = False) -> int:
        """
        Convert notebook(s) to the specified format.
        
        Args:
            note_path: Path to a single .ipynb file or directory containing notebooks
            output_dir: Output directory (defaults to format-specific folder)
            overwrite: If True, overwrite existing files
            
        Returns:
            Number of files processed
        """
        note_path = self._to_path(note_path)
        
        # Set default output directory based on format
        if output_dir is None:
            output_dir = f'./{self.output_format}s'
        output_dir = self._to_path(output_dir)
        
        count = 0
        
        # Single file conversion
        if note_path.is_file() and note_path.suffix == '.ipynb':
            self._convert_single_file(note_path, output_dir, overwrite)
            count = 1
        
        # Directory conversion
        else:
            paths_pattern = os.path.join(note_path, "*.ipynb")
            notebook_files = glob.glob(paths_pattern)
            
            if not notebook_files:
                print(f"No .ipynb files found in {note_path}")
                return 0
            
            print(f"Found {len(notebook_files)} notebook(s) to convert")
            for p in notebook_files:
                self._convert_single_file(self._to_path(p), output_dir, overwrite)
                count += 1
        
        print(f"\n✓ Converted {count} file(s) to {self.output_format} format")
        return count


# Convenience functions for common conversions
def ipynb_to_pyscripts(note_path: str | pathlib.Path, output_dir='./pyscripts', overwrite=False):
    """Convert notebooks to Python scripts (.py)"""
    converter = NotebookConverter('script')
    return converter.convert(note_path, output_dir, overwrite)


def ipynb_to_markdown(note_path: str | pathlib.Path, output_dir='./markdown', overwrite=False):
    """Convert notebooks to Markdown files (.md) - ideal for NotebookLM"""
    converter = NotebookConverter('markdown')
    return converter.convert(note_path, output_dir, overwrite)


def ipynb_to_html(note_path: str | pathlib.Path, output_dir='./html', overwrite=False):
    """Convert notebooks to HTML files"""
    converter = NotebookConverter('html')
    return converter.convert(note_path, output_dir, overwrite)


