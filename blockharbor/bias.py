from .input_vector import vector

def bias_terms(bias, size):
    return (0.0,)*size if bias is None else vector(bias,size)

def add_bias(values, bias):
    return tuple(value+offset for value,offset in zip(values,bias))
