import json

from blockharbor import Affine, Geometry, Network, ShardPlan, choose_layout, compress as sparse, export, export_shards, merge_shards, multiply, plan_deployment, restore, restore_shards, split_shards, transpose_multiply, uniform_plans
from blockharbor.batch import multiply_batch
from blockharbor.constraints import Limits
from blockharbor.deployment import encode_manifest
from blockharbor.distributed import distributed_batch, distributed_multiply, distributed_transpose_multiply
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


def deploy_plan():
    weights = sparse(matrix(),Geometry(2,2))
    block_rows = len(weights.stripes)
    layouts = [uniform_plans(nodes,block_rows) for nodes in (1,2)]
    single_bytes = sum(shard.bytes for shard in split_shards(weights,layouts[0]))
    selected,report = plan_deployment(weights,layouts,single_bytes)
    assert selected is not None and selected.exact and len(selected.plans) == 1
    assert all(item['exact'] and item['total_slots'] for item in report)
    rejected,failed = plan_deployment(weights,layouts,1)
    assert rejected is None and all(item['failures'] for item in failed)
    fine = sparse(matrix(),Geometry(1,1))
    fine_rows = len(fine.stripes)
    gap = (ShardPlan('a',0,1),ShardPlan('b',2,fine_rows))
    invalid,invalid_report = plan_deployment(fine,[gap],10**9)
    assert invalid is None and invalid_report[0]['failures']
    return {'selected_shards': len(selected.plans),'report': report,'rejected': failed,
            'invalid_layout': invalid_report[0]['failures']}


def deploy_artifacts():
    weights = sparse(matrix(),Geometry(2,3))
    plans = uniform_plans(2,len(weights.stripes))
    shards = split_shards(weights,plans)
    blobs = export_shards(shards)
    selected,_ = plan_deployment(weights,[plans],10**9)
    manifest = json.loads(encode_manifest(selected))
    reloaded = restore_shards(blobs,[ShardPlan(entry['name'],*entry['block_row_range'])
                                     for entry in manifest['shards']])
    assert merge_shards(reloaded) == weights
    assert all(restore(blob).geometry == weights.geometry for blob in blobs)
    return {'shards': len(blobs),'artifact_bytes': [len(blob) for blob in blobs],
            'manifest_slots': manifest['total_slots'],
            'retained_slots': [entry['retained_slots'] for entry in manifest['shards']]}


def distributed():
    weights = sparse(matrix(),Geometry(2,3))
    shards = split_shards(weights,uniform_plans(2,len(weights.stripes)))
    x = (2,3,0,7,4)
    forward = distributed_multiply(shards,x)
    batch = distributed_batch(shards,[x,(0,0,0,0,0)])
    transposed_result = distributed_transpose_multiply(shards,(2,0,4))
    assert forward == multiply(weights,x)
    assert batch == (multiply(weights,x),multiply(weights,(0,0,0,0,0)))
    assert transposed_result == transpose_multiply(weights,(2,0,4))
    shuffled = list(reversed(shards))
    assert distributed_multiply(shuffled,x) == forward
    assert distributed_transpose_multiply(shuffled,(2,0,4)) == transposed_result
    return {'forward': forward,'batch': batch,'transpose': transposed_result,
            'order_independent': True}
