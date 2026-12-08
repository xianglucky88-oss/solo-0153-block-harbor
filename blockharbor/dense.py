from math import isfinite

def dense(rows):
    matrix = tuple(tuple(map(float,row)) for row in rows)
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError('expected nonempty rectangular matrix')
    if any(not isfinite(value) for row in matrix for value in row):
        raise ValueError('matrix contains nonfinite values')
    return matrix
