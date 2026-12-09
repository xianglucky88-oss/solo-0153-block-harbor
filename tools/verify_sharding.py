"""End-to-end checks for sharded deployment (not part of the shipped library)."""
import json
import random
import sys

sys.path.insert(0, '/workspace')

from blockharbor import (
    Geometry,
    ShardPlan,
    compress,
    deployment_report,
    distributed_batch,
    distributed_batch_blob,
    distributed_multiply,
    distributed_multiply_blob,
    distributed_transpose_multiply,
    distributed_transpose_multiply_blob,
    encode_manifest,
    export,
    export_shards,
    merge_shards,
    multiply,
    plan_deployment,
    restore,
    restore_shards,
    shard_manifest,
    split_shards,
    transpose_multiply,
    uniform_plans,
    validate_plans,
)
from blockharbor.expand import expand
from blockharbor.reference import dense_result


def make_matrix(rows, cols, density, seed):
    rng = random.Random(seed)
    return tuple(tuple(round(rng.uniform(-9, 9), 3) if rng.random() < density else 0.0
                       for _ in range(cols)) for _ in range(rows))


def check(condition, label):
    if not condition:
        raise AssertionError(label)
    print('ok:', label)


def main():
    matrix = make_matrix(11, 17, 0.55, 7)
    geometry = Geometry(3, 4)
    weight = compress(matrix, geometry)
    block_rows = len(weight.stripes)

    # --- splitting & exact retention ---
    plans = uniform_plans(4, block_rows)
    shards = split_shards(weight, plans)
    check(len(shards) == 4, 'four shards built')
    merged = merge_shards(shards)
    check(merged == weight, 'merged shards equal original sparse weight')
    check(expand(merged) == matrix, 'expanded shards equal original dense matrix')

    # independently reloadable artifacts
    blobs = export_shards(shards)
    reloaded = restore_shards(blobs, plans)
    check(merge_shards(reloaded) == weight, 'artifacts restore independently and re-merge')
    for blob in blobs:
        check(restore(blob).geometry == weight.geometry, 'shard blob is a standard versioned artifact')

    # manifest content: ranges and retained slot positions
    manifest = json.loads(encode_manifest(plan_deployment(weight, [plans], 10 ** 9)[0]))
    covered = sorted((r, c) for shard in manifest['shards'] for r, c in shard['retained_slots'])
    expected_positions = sorted((i, t.column) for i, stripe in enumerate(weight.stripes) for t in stripe)
    check(covered == expected_positions, 'manifest lists every retained coefficient slot')
    check([shard['matrix_row_range'] for shard in manifest['shards']]
          == [[0, 3], [3, 6], [6, 9], [9, 11]], 'manifest gives logical row ranges incl. edge block')
    check(manifest['total_slots'] == sum(shard.slots for shard in shards), 'slot total in manifest')

    # --- candidate evaluation and selection ---
    layouts = [uniform_plans(n, block_rows) for n in (1, 2, 3, 4)]
    cost_one = sum(s.bytes for s in split_shards(weight, layouts[0]))
    cost_two = sum(s.bytes for s in split_shards(weight, layouts[1]))
    check(cost_two > cost_one, 'more shards cost more header/index bytes')

    selected, report = plan_deployment(weight, layouts, cost_one)
    check(selected is not None and len(selected.plans) == 1,
          'tight budget selects the one-shard layout')
    check(all(item['exact'] for item in report) and all(item['total_bytes'] > 0 for item in report),
          'report discloses exactness and bytes for every candidate')
    check(all(item['total_slots'] == manifest['total_slots'] for item in report),
          'report slot total matches retained coefficients')

    selected2, _ = plan_deployment(weight, layouts, 10 ** 9)
    check(len(selected2.plans) == 1, 'fewest-slot tie break still picks single-shard minimum')

    # --- all candidates fail: reasons are reported ---
    none_selected, failed_report = plan_deployment(weight, layouts, 1)
    check(none_selected is None, 'no layout fits a one-byte budget')
    check(all(not item['feasible'] and item['failures'] for item in failed_report),
          'each failed candidate carries a reason')
    check(all('budget' in item['failures'][0] for item in failed_report), 'budget reason explicit')

    # invalid partition: gap
    bad = (ShardPlan('a', 0, 1), ShardPlan('b', 2, block_rows))
    bad_selected, bad_report = plan_deployment(weight, [bad], 10 ** 9)
    check(bad_selected is None and bad_report[0]['failures'], 'gap partition rejected with reason')

    # --- distributed math: single vector, batch, transpose, edge blocks ---
    rng = random.Random(11)
    vectors = [tuple(rng.uniform(-5, 5) for _ in range(weight.cols)) for _ in range(5)]
    for nodes in (1, 2, 3, 4, block_rows):
        node_plans = uniform_plans(nodes, block_rows)
        node_shards = split_shards(weight, node_plans)
        node_blobs = export_shards(node_shards)
        for x in vectors:
            ref = multiply(weight, x)
            check(distributed_multiply(node_shards, x) == ref, f'forward n={nodes}')
            check(distributed_multiply_blob(node_blobs, x) == ref, f'forward blob n={nodes}')
        check(distributed_batch(node_shards, vectors)
              == tuple(multiply(weight, x) for x in vectors), f'batch n={nodes}')
        check(distributed_batch_blob(node_blobs, vectors)
              == tuple(dense_result(matrix, x) for x in vectors), f'batch blob vs dense n={nodes}')
        check(distributed_batch(node_shards, []) == (), 'empty batch')
        left = [rng.uniform(-5, 5) for _ in range(weight.rows)]
        tref = transpose_multiply(weight, left)
        check(distributed_transpose_multiply(node_shards, left) == tref,
              f'transpose bit-exact n={nodes}')
        check(distributed_transpose_multiply_blob(node_blobs, left) == tref,
              f'transpose blob bit-exact n={nodes}')

    # order independence: shuffle shard arrival order
    shuffled = list(shards)
    rng.shuffle(shuffled)
    check(distributed_multiply(shuffled, vectors[0]) == multiply(weight, vectors[0]),
          'forward independent of shard order')
    check(distributed_transpose_multiply(shuffled, vectors[0][:weight.rows])
          == transpose_multiply(weight, vectors[0][:weight.rows]),
          'transpose independent of shard order')

    # transpose exactness under an adversarial nested-fsum case (1 ulp trap)
    tiny = 1e-300
    adversarial_matrix = ((1.0, 0.0), (tiny, 1.0), (0.0, -tiny))
    aw = compress(adversarial_matrix, Geometry(2, 2))
    a_shards = split_shards(aw, uniform_plans(2, len(aw.stripes)))
    ax = (1e300, 1e300, 1e300)
    check(distributed_transpose_multiply(a_shards, ax) == transpose_multiply(aw, ax),
          'adversarial transpose stays bit-exact through term-level global fsum')

    # input validation
    for bad_input in (vectors[0][:-1], ('nan',) + vectors[0][1:]):
        try:
            distributed_multiply(shards, bad_input)
        except ValueError:
            pass
        else:
            raise AssertionError('bad forward input accepted')
    try:
        distributed_transpose_multiply(shards, vectors[0][:weight.rows - 1])
    except ValueError:
        pass
    else:
        raise AssertionError('bad transpose input accepted')
    try:
        plan_deployment(weight, [], 100)
    except ValueError:
        pass
    else:
        raise AssertionError('empty layouts accepted')
    try:
        plan_deployment(weight, [plans], -1)
    except ValueError:
        pass
    else:
        raise AssertionError('negative budget accepted')

    # old whole-weight artifact path unchanged
    check(restore(export(weight)) == weight, 'legacy export/restore still works')

    # plan validation helpers
    try:
        uniform_plans(99, block_rows)
    except ValueError:
        pass
    else:
        raise AssertionError('more nodes than block rows accepted')
    print('\nALL CHECKS PASSED')


if __name__ == '__main__':
    main()
