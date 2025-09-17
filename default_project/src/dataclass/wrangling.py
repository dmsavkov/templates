from mlserve.dataclass.wrangling import ClipColumns
from dataclasses import dataclass, field
from typing import List

@dataclass
class DefaultClipColumns(ClipColumns):  
    small: List[str] = field(default_factory=lambda: [])
    moderate: List[str] = field(default_factory=lambda: [])
    extreme: List[str] = field(default_factory=lambda: [])
    bound_type: str = 'upper'