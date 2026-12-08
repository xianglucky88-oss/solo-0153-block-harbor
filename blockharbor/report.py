from .effort import coefficient_visits
from .size import artifact_size

def describe(sparse):
    visits = coefficient_visits(sparse)
    return {'rows':sparse.rows,'columns':sparse.cols,'stored_blocks':sum(map(len,sparse.stripes)),
            'coefficients':visits,'density':visits/(sparse.rows*sparse.cols),'artifact_bytes':artifact_size(sparse)}
