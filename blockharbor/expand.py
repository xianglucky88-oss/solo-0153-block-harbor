from .block_rows import block_rows

def expand(sparse):
    matrix = [[0.0]*sparse.cols for _ in range(sparse.rows)]
    for i in range(len(sparse.stripes)):
        for local,start,weights in block_rows(sparse,i):
            matrix[i*sparse.geometry.rows+local][start:start+len(weights)] = weights
    return tuple(tuple(row) for row in matrix)
