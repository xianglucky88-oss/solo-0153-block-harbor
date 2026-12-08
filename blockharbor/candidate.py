from dataclasses import dataclass
from .sparse import Sparse

@dataclass(frozen=True)
class Candidate:
    sparse: Sparse
    threshold: float
    bytes: int
    visits: int
    error: float

    def ranking(self):
        return self.visits,self.bytes,self.error,self.sparse.geometry.rows,self.sparse.geometry.cols,self.threshold
