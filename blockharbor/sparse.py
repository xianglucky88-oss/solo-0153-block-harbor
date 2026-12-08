from dataclasses import dataclass
from .geometry import Geometry
from .indexing import verify_rows

@dataclass(frozen=True)
class Sparse:
    rows: int
    cols: int
    geometry: Geometry
    stripes: tuple

    def __post_init__(self):
        if any(type(value) is not int or not 1 <= value <= 2**32-1 for value in (self.rows,self.cols)):
            raise ValueError('invalid matrix dimensions')
        stripes = tuple(tuple(stripe) for stripe in self.stripes)
        verify_rows(self.rows,self.cols,self.geometry,stripes)
        object.__setattr__(self,'stripes',stripes)
