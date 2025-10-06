import os
import glob
import pathlib
from abc import ABC, abstractmethod
from typing import Literal


class BaseConverter(ABC):
    """
    Base class for file converters.
    Provides common functionality for path handling and directory management.
    """
    
    def __init__(self, output_dir: str | pathlib.Path = None):
        """
        Initialize base converter.
        
        Args:
            output_dir: Output directory for converted files
        """
        self.output_dir = self._to_path(output_dir) if output_dir else None
    
    def _to_path(self, path: str | pathlib.Path) -> pathlib.Path:
        """Convert string to Path if needed."""
        return pathlib.Path(path) if isinstance(path, str) else path
    
    def _ensure_output_dir(self, output_dir: pathlib.Path):
        """Create output directory if it doesn't exist."""
        output_dir.mkdir(exist_ok=True, parents=True)
    
    @abstractmethod
    def convert(self, source_path: str | pathlib.Path, output_dir: str | pathlib.Path = None, 
                overwrite: bool = False) -> int:
        """Convert file(s) to target format."""
        pass


class NotebookConverter(BaseConverter):
    """
    Convert Jupyter notebooks to various formats using nbconvert.
    
    Supported formats: script (.py), markdown (.md), html, pdf, latex, rst, asciidoc
    """
    
    FORMAT_EXTENSIONS = {
        'script': '.py',
        'markdown': '.md',
        'html': '.html',
        'pdf': '.pdf',
        'latex': '.tex',
        'rst': '.rst',
        'asciidoc': '.asciidoc'
    }
    
    NOTEBOOK_EXTENSIONS = ['.ipynb', '.xpynb']
    
    def __init__(self, output_format: str = 'script', output_dir: str | pathlib.Path = None):
        """
        Initialize notebook converter.
        
        Args:
            output_format: Target format (script, markdown, html, pdf, latex, rst, asciidoc)
            output_dir: Output directory (defaults to format-specific folder)
        """
        if output_format not in self.FORMAT_EXTENSIONS:
            raise ValueError(f"Unsupported format. Choose from: {list(self.FORMAT_EXTENSIONS.keys())}")
        
        self.output_format = output_format
        self.output_extension = self.FORMAT_EXTENSIONS[output_format]
        
        # Set default output directory based on format if not provided
        default_dir = output_dir or f'./{output_format}s'
        super().__init__(default_dir)
    
    def _convert_single_file(self, note_file: pathlib.Path, output_dir: pathlib.Path, overwrite: bool):
        """Convert a single notebook file."""
        self._ensure_output_dir(output_dir)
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
    
    def convert(self, source_path: str | pathlib.Path, output_dir: str | pathlib.Path = None, 
                overwrite: bool = False) -> int:
        """
        Convert notebook(s) to the specified format.
        
        Args:
            source_path: Path to a single notebook file or directory containing notebooks
            output_dir: Output directory (uses instance default if not specified)
            overwrite: If True, overwrite existing files
            
        Returns:
            Number of files processed
        """
        source_path = self._to_path(source_path)
        output_dir = self._to_path(output_dir) if output_dir else self.output_dir
        
        count = 0
        
        # Single file conversion
        if source_path.is_file() and source_path.suffix in self.NOTEBOOK_EXTENSIONS:
            self._convert_single_file(source_path, output_dir, overwrite)
            count = 1
        
        # Directory conversion
        elif source_path.is_dir():
            notebook_files = []
            for ext in self.NOTEBOOK_EXTENSIONS:
                notebook_files.extend(glob.glob(os.path.join(source_path, f"*{ext}")))
            
            if not notebook_files:
                print(f"No notebook files found in {source_path}")
                return 0
            
            print(f"Found {len(notebook_files)} notebook(s) to convert")
            for file_path in notebook_files:
                self._convert_single_file(self._to_path(file_path), output_dir, overwrite)
                count += 1
        
        else:
            print(f"Invalid path: {source_path}")
            return 0
        
        print(f"\n✓ Converted {count} file(s) to {self.output_format} format")
        return count

class ScriptConverter(BaseConverter):
    """
    Convert script files (.py, .R, .Rmd) to Markdown format.
    Creates markdown files with code wrapped in appropriate code blocks.
    """
    
    LANGUAGE_MAP = {
        '.py': 'python',
        '.r': 'r',
        '.R': 'r',
        '.rmd': 'r',
        '.Rmd': 'r'
    }
    
    def __init__(self, file_extensions: list[str] = None, output_dir: str | pathlib.Path = './markdown_scripts'):
        """
        Initialize script converter.
        
        Args:
            file_extensions: List of extensions to convert (default: ['.py', '.r', '.R', '.Rmd', '.rmd'])
            output_dir: Output directory for markdown files
        """
        self.file_extensions = file_extensions or ['.py', '.r', '.R', '.Rmd', '.rmd']
        super().__init__(output_dir)
    
    def _convert_single_file(self, script_file: pathlib.Path, output_dir: pathlib.Path, overwrite: bool):
        """Convert a single script file to markdown."""
        self._ensure_output_dir(output_dir)
        output_path = output_dir / f"{script_file.stem}.md"
        
        if not overwrite and output_path.exists():
            print(f"File {output_path} already exists. Skipping.")
            return False
        
        # Determine language for code block
        language = self.LANGUAGE_MAP.get(script_file.suffix, 'text')
        
        # Read source file
        try:
            with open(script_file, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"✗ Failed to read: {script_file.name} - {e}")
            return False
        
        # Create markdown with code block
        markdown_content = f"# {script_file.name}\n\n```{language}\n{content}\n```\n"
        
        # Write markdown file
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(markdown_content)
            print(f"✓ Converted: {script_file.name} -> {output_path.name}")
            return True
        except Exception as e:
            print(f"✗ Failed to write: {output_path.name} - {e}")
            return False
    
    def convert(self, source_path: str | pathlib.Path, output_dir: str | pathlib.Path = None, 
                overwrite: bool = False) -> int:
        """
        Convert script file(s) to markdown.
        
        Args:
            source_path: Path to a single script file or directory containing scripts
            output_dir: Output directory (uses instance default if not specified)
            overwrite: If True, overwrite existing files
            
        Returns:
            Number of files processed
        """
        source_path = self._to_path(source_path)
        output_dir = self._to_path(output_dir) if output_dir else self.output_dir
        
        count = 0
        
        # Single file conversion
        if source_path.is_file() and source_path.suffix in self.file_extensions:
            if self._convert_single_file(source_path, output_dir, overwrite):
                count = 1
        
        # Directory conversion
        elif source_path.is_dir():
            script_files = []
            for ext in self.file_extensions:
                script_files.extend(glob.glob(os.path.join(source_path, f"*{ext}")))
            
            if not script_files:
                print(f"No script files found in {source_path}")
                return 0
            
            print(f"Found {len(script_files)} script(s) to convert")
            for file_path in script_files:
                if self._convert_single_file(self._to_path(file_path), output_dir, overwrite):
                    count += 1
        
        else:
            print(f"Invalid path: {source_path}")
            return 0
        
        print(f"\n✓ Converted {count} script(s) to markdown")
        return count


# Adapter functions for easy access
def jupyter_to_pyscripts(source_path: str | pathlib.Path, output_dir='./pyscripts', overwrite=False):
    """Convert Jupyter notebooks to Python scripts (.py)"""
    converter = NotebookConverter('script', output_dir)
    return converter.convert(source_path, overwrite=overwrite)


def jupyter_to_markdown(source_path: str | pathlib.Path, output_dir='./markdown', overwrite=False):
    """Convert Jupyter notebooks to Markdown files (.md)"""
    converter = NotebookConverter('markdown', output_dir)
    return converter.convert(source_path, overwrite=overwrite)


def jupyter_to_html(source_path: str | pathlib.Path, output_dir='./html', overwrite=False):
    """Convert Jupyter notebooks to HTML files"""
    converter = NotebookConverter('html', output_dir)
    return converter.convert(source_path, overwrite=overwrite)


def py_to_markdown(source_path: str | pathlib.Path, output_dir='./markdown_py', overwrite=False):
    """Convert Python scripts to Markdown"""
    converter = ScriptConverter(file_extensions=['.py'], output_dir=output_dir)
    return converter.convert(source_path, overwrite=overwrite)


def r_to_markdown(source_path: str | pathlib.Path, output_dir='./markdown_r', overwrite=False):
    """Convert R scripts to Markdown"""
    converter = ScriptConverter(file_extensions=['.r', '.R', '.Rmd', '.rmd'], output_dir=output_dir)
    return converter.convert(source_path, overwrite=overwrite)


def scripts_to_markdown(source_path: str | pathlib.Path, output_dir='./markdown_all', overwrite=False):
    """Convert both Python and R scripts to Markdown"""
    converter = ScriptConverter(output_dir=output_dir)
    return converter.convert(source_path, overwrite=overwrite)

def to_markdown(source_path: str | pathlib.Path, output_dir: str | pathlib.Path = None, 
                overwrite: bool = False) -> int:
    converter_scripts = ScriptConverter(output_dir=output_dir)
    converter_jupyter = NotebookConverter('markdown', output_dir)
    return converter_jupyter.convert(source_path, overwrite=overwrite) * converter_scripts.convert(source_path, overwrite=overwrite)
