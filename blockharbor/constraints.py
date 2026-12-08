from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Limits:
    bytes: int
    error: float

    def __post_init__(self):
        if type(self.bytes) is not int or self.bytes < 0 or not isfinite(self.error) or self.error < 0:
            raise ValueError('invalid layout capabilities')

    def allows(self,candidate):
        return candidate.bytes <= self.bytes and candidate.error <= self.error
