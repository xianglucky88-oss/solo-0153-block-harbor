"""Randomized stress test for shard exactness across geometries and partitions."""
import random
import sys

sys.path.insert(0, '/workspace')

from blockharbor import (
    Geometry,
    ShardPlan,
    compress,
    distributed_batch,
    distributed_multiply,
    distributed_transpose_multiply,
    export_shards,
    merge_shards,
    multiply,
    plan_deployment,
    restore_shards,
    split_shards,
    transpose_multiply,
    uniform_plans,
)
from blockharbor.expand import expand


def random_partition(block_rows, rng):
    if block_rows == 1:
        return (ShardPlan('s0', 0, 1),)
    cuts = sorted(rng.sample(range(1, block_rows), rng.randint(1, min(3, block_rows - 1))))
    bounds = (0,) + tuple(cuts) + (block_rows,)
    return tuple(ShardPlan(f's{k}', a, b) for k, (a, b) in enumerate(zip(bounds, bounds[1:])))


def main():
    rng = random.Random(2026)
    cases = 0
    for trial in range(400):
        rows = rng.randint(1, 20)
        cols = rng.randint(1, 20)
        bh = rng.randint(1, 6)
        bw = rng.randint(1, 6)
        scale = rng.choice([1e-300, 1e-10, 1.0, 1e10, 1e100])
        matrix = tuple(tuple(round(rng.uniform(-9, 9) * scale, 6)
                             if rng.random() < rng.uniform(0.2, 0.9) else 0.0
                             for _ in range(cols)) for _ in range(rows))
        weight = compress(matrix, Geometry(bh, bw))
        assert expand(weight) == matrix
        block_rows = len(weight.stripes)
        plans = random_partition(block_rows, rng)
        shards = split_shards(weight, plans)
        assert merge_shards(shards) == weight

        # artifacts independently reload
        blobs = export_shards(shards)
        assert merge_shards(restore_shards(blobs, plans)) == weight

        for _ in range(3):
            x = [rng.uniform(-7, 7) * rng.choice([1.0, 1e-100, 1e100]) for _ in range(cols)]
            assert distributed_multiply(shards, x) == multiply(weight, x)
            batch = distributed_batch(shards, [x, [0.0] * cols, x])
            assert batch == (multiply(weight, x), tuple([0.0] * rows), multiply(weight, x))
            left = [rng.uniform(-7, 7) * rng.choice([1.0, 1e-100, 1e100])
                    for _ in range(rows)]
            assert distributed_transpose_multiply(shards, left) == transpose_multiply(weight, left)
            # shuffled arrival order
            order = list(shards)
            rng.shuffle(order)
            assert distributed_multiply(order, x) == multiply(weight, x)
            assert distributed_transpose_multiply(order, left) == transpose_multiply(weight, left)
        cases += 1

        # every uniform layout is either deployable or honestly reported infeasible
        nodes = rng.randint(1, block_rows)
        selected, report = plan_deployment(
            weight, [uniform_plans(nodes, block_rows)], 10 ** 12)
        assert selected is not None and all(item['exact'] for item in report)

    print(f'stress passed: {cases} randomized geometries/partitions')


if __name__ == '__main__':
    main()
