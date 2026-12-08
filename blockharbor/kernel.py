from math import fsum
from .block_rows import block_rows

def kernel(sparse, inputs):
    outputs = []
    for stripe_index in range(len(sparse.stripes)):
        height = min(sparse.geometry.rows,sparse.rows-stripe_index*sparse.geometry.rows)
        segments = [[] for _ in range(height)]
        for local,start,weights in block_rows(sparse,stripe_index):
            segments[local].append((start,weights))
        for row in segments:
            outputs.append(fsum(weight*inputs[start+offset] for start,weights in row
                                for offset,weight in enumerate(weights)))
    return tuple(outputs)
