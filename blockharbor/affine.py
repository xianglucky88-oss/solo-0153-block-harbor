from dataclasses import dataclass
from .batch import multiply_batch
from .bias import add_bias, bias_terms
from .sparse import Sparse

@dataclass(frozen=True)
class Affine:
    weights: Sparse
    bias: tuple[float, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self,'bias',bias_terms(self.bias,self.weights.rows))

    def run(self, examples):
        return tuple(add_bias(row,self.bias) for row in multiply_batch(self.weights,examples))
