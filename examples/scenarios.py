from blockharbor import Affine, Geometry, Network, choose_layout, compress as sparse, export, multiply, restore, transpose_multiply
from blockharbor.batch import multiply_batch
from blockharbor.constraints import Limits
from blockharbor.expand import expand
from blockharbor.reference import dense_result
from blockharbor.report import describe
from blockharbor.transpose_index import transposed


def matrix():
    return ((2,0,0,0,1),(0,0,0,0,0.1),(0,0,0,0,3))


def compress():
    weights = sparse(matrix(),Geometry(2,2))
    assert expand(weights) == matrix() and describe(weights)['stored_blocks'] == 3
    return describe(weights)


def tails():
    weights = sparse(matrix(),Geometry(2,3))
    last = weights.stripes[-1][-1]
    assert last.values == (0,3) and expand(weights) == matrix()
    return {'width': len(last.values),'output': multiply(weights,(0,0,0,0,2))}


def matvec():
    x = (2,3,0,7,4)
    weights = sparse(matrix(),Geometry(2,2))
    assert multiply(weights,x) == dense_result(matrix(),x)
    try:
        multiply(weights,x[:-1])
    except ValueError:
        return multiply(weights,x)
    raise AssertionError('accepted incompatible input width')


def batch():
    weights = sparse(matrix(),Geometry(1,2))
    examples = ((1,0,0,0,0),(0,0,0,0,1),(-1,0,2,3,-1))
    actual = multiply_batch(weights,(x for x in examples))
    assert actual == tuple(dense_result(matrix(),x) for x in examples) and multiply_batch(weights,[]) == ()
    return actual


def transpose():
    weight = sparse(matrix(),Geometry(2,3))
    x = (2,0,4)
    assert expand(transposed(weight)) == tuple(zip(*matrix()))
    assert transposed(transposed(weight)) == weight
    result = transpose_multiply(weight,x)
    assert result == dense_result(tuple(zip(*matrix())),x)
    return result


def bias():
    layer = Affine(sparse(matrix(),Geometry(2,2)),(1,2,3))
    result = layer.run([(0,0,0,0,0),(1,0,0,0,1)])
    assert result == ((1,2,3),(4,2.1,6))
    return result


def planning():
    args = (matrix(),[(1,0,0,0,1)],(Geometry(1,1),Geometry(2,2)),(0,0.2))
    strict,strict_trials = choose_layout(*args,Limits(100,0.01))
    loose,loose_trials = choose_layout(*args,Limits(100,0.11))
    assert strict.error == 0 and strict.visits == 4 and loose.visits == 3
    assert len(strict_trials) == len(loose_trials) == 4 and len(export(loose.sparse)) == loose.bytes
    return {'strict': strict.ranking(), 'loose': loose.ranking()}


def reject():
    best,trials = choose_layout(matrix(),[(1,0,0,0,1)],(Geometry(1,1),),(0,0.2),Limits(1,0.01))
    assert best is None and len(trials) == 2
    return {'best': best, 'candidate_bytes': [trial.bytes for trial in trials]}


def artifact():
    weight = sparse(matrix(),Geometry(2,2))
    blob = export(weight)
    assert restore(blob) == weight and len(blob) == describe(weight)['artifact_bytes']
    for invalid in (blob[:10],blob[:-1],blob+b'X',b'X'+blob[1:]):
        try:
            restore(invalid)
        except ValueError:
            continue
        raise AssertionError('accepted malformed artifact')
    return {'size': len(blob),'malformed_rejected': 4}


def network():
    first = Affine(restore(export(sparse(matrix(),Geometry(2,2)))),(-3,0,1))
    second = Affine(sparse(((1,0,1),(-1,2,0)),Geometry(2,2)),(0,2))
    combined = Network(((first,'relu'),(second,'linear')))
    result = combined.run([(1,0,0,0,1),(0,0,0,0,0)])
    assert result == ((4,2.2),(1,2))
    return result
