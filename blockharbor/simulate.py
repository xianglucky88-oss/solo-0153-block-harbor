from .batch import multiply_batch
from .candidate import Candidate
from .compress import compress
from .effort import coefficient_visits
from .error import maximum_error
from .size import artifact_size

def simulate(dense, inputs, reference, geometry, threshold):
    weight = compress(dense,geometry,threshold)
    computed = multiply_batch(weight,inputs)
    return Candidate(weight,threshold,artifact_size(weight),coefficient_visits(weight),maximum_error(reference,computed))
