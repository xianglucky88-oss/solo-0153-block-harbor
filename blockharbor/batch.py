from .input_vector import vector
from .kernel import kernel

def multiply_batch(sparse, examples):
    prepared = tuple(vector(inputs,sparse.cols) for inputs in examples)
    return tuple(kernel(sparse,inputs) for inputs in prepared)
