from .dense import dense
from .input_vector import vector
from .reference import dense_result
from .simulate import simulate

def choose_layout(matrix, examples, geometries, thresholds, limits):
    truth = dense(matrix)
    vectors = tuple(vector(row,len(truth[0])) for row in examples)
    if not vectors:
        raise ValueError('calibration vectors required')
    reference = tuple(dense_result(truth,row) for row in vectors)
    levels = tuple(thresholds)
    trials = tuple(simulate(truth,vectors,reference,layout,limit)
                   for layout in geometries for limit in levels)
    if not trials:
        raise ValueError('no layout candidates configured')
    allowed = [item for item in trials if limits.allows(item)]
    return (min(allowed,key=lambda item:item.ranking()) if allowed else None),trials
