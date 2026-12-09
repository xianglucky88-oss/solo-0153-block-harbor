from math import fsum

from .artifact import restore
from .block_rows import block_rows
from .input_vector import vector
from .kernel import kernel


def _objects(shards):
    resolved = tuple(restore(shard) if isinstance(shard, (bytes, bytearray, memoryview))
                     else shard.sparse if hasattr(shard, 'sparse') else shard
                     for shard in shards)
    if not resolved:
        raise ValueError('at least one shard is required')
    geometry = resolved[0].geometry
    if any((part.rows, part.cols, part.geometry)
           != (resolved[0].rows, resolved[0].cols, geometry) for part in resolved[1:]):
        raise ValueError('shards do not share logical dimensions and block geometry')
    return resolved


def distributed_multiply(shards, inputs):
    """Forward mat-vector product over shards, independent of shard order.

    Every output row is owned by exactly one shard; missing block rows act as
    zero weight and contribute nothing.
    """

    parts = _objects(shards)
    prepared = vector(inputs, parts[0].cols)
    width = parts[0].rows
    columns = [[] for _ in range(width)]
    for part in parts:
        for row, value in enumerate(kernel(part, prepared)):
            columns[row].append(value)
    return tuple(fsum(values) for values in columns)


def distributed_batch(shards, examples):
    """Batch forward products; input order is preserved and empty batches run."""

    parts = _objects(shards)
    prepared = tuple(vector(inputs, parts[0].cols) for inputs in examples)
    width = parts[0].rows
    results = []
    for row_inputs in prepared:
        columns = [[] for _ in range(width)]
        for part in parts:
            for row, value in enumerate(kernel(part, row_inputs)):
                columns[row].append(value)
        results.append(tuple(fsum(values) for values in columns))
    return tuple(results)


def transpose_terms(sparse, inputs):
    """Raw weight*input products of one shard under transposed multiplication.

    Terms are built directly in the original matrix coordinates (output column
    ``j`` accumulates ``W[i, j] * x[i]``), so ragged edge blocks need no padding.
    Collecting the products lets the caller run a single global summation, so a
    result spanning several shards is bit-identical to the whole-weight kernel
    regardless of which shard produced each term or in what order they arrive.
    """

    prepared = vector(inputs, sparse.rows)
    terms = [[] for _ in range(sparse.cols)]
    for stripe_index in range(len(sparse.stripes)):
        row_base = stripe_index * sparse.geometry.rows
        for local, start, weights in block_rows(sparse, stripe_index):
            input_value = prepared[row_base + local]
            for offset, weight in enumerate(weights):
                terms[start + offset].append(weight * input_value)
    return tuple(tuple(group) for group in terms)


def distributed_transpose_multiply(shards, inputs):
    """Transpose mat-vector product assembled from per-shard partial products."""

    parts = _objects(shards)
    prepared = vector(inputs, parts[0].rows)
    width = parts[0].cols
    terms = [[] for _ in range(width)]
    for part in parts:
        for row, partial in enumerate(transpose_terms(part, prepared)):
            terms[row].extend(partial)
    return tuple(fsum(values) for values in terms)


def distributed_multiply_blob(blobs, inputs):
    return distributed_multiply(tuple(restore(blob) for blob in blobs), inputs)


def distributed_batch_blob(blobs, examples):
    return distributed_batch(tuple(restore(blob) for blob in blobs), examples)


def distributed_transpose_multiply_blob(blobs, inputs):
    return distributed_transpose_multiply(tuple(restore(blob) for blob in blobs), inputs)
