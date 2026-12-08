from .input_vector import vector
from .kernel import kernel
from .transpose_index import transposed

def multiply(sparse, inputs):
    return kernel(sparse,vector(inputs,sparse.cols))

def transpose_multiply(sparse, inputs):
    return kernel(transposed(sparse),vector(inputs,sparse.rows))
