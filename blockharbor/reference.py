from math import fsum

def dense_result(matrix, inputs):
    return tuple(fsum(weight*value for weight,value in zip(row,inputs)) for row in matrix)
