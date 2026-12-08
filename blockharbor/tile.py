from math import isfinite
from dataclasses import dataclass

@dataclass(frozen=True)
class Tile:
    column: int
    values: tuple[float, ...]

    def __post_init__(self):
        if type(self.column) is not int or self.column < 0:
            raise ValueError('invalid tile column')
        object.__setattr__(self,'values',tuple(self.values))
        if any(not isfinite(value) for value in self.values):
            raise ValueError('invalid tile coefficients')
