from dataclasses import dataclass, field
from typing import List

# Useful for absolutely productionized code.

@dataclass
class MissingColumns:
    small: List[str] = field(default_factory=lambda: [])
    moderate: List[str] = field(default_factory=lambda: [])
    extreme: List[str] = field(default_factory=lambda: [])

@dataclass
class ClipColumns:
    small: List[str] = field(default_factory=lambda: [])
    moderate: List[str] = field(default_factory=lambda: [])
    extreme: List[str] = field(default_factory=lambda: [])

    group_quantiles: List[float] = field(default_factory=lambda: [0.99, 0.95, 0.9])
    bound_type: str = 'both'
    all_types: List[str] = field(default_factory=lambda: ['small', 'moderate', 'extreme'])
    
@dataclass
class WranglingColumnsConfig:
    clip_columns: ClipColumns = field(default_factory=ClipColumns)
    missing_columns: MissingColumns = field(default_factory=MissingColumns)

    outliers: List[str] = field(default_factory=lambda: [])