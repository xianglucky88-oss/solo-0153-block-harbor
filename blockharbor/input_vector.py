from math import isfinite

def vector(values, width):
    result = tuple(map(float,values))
    if len(result) != width or any(not isfinite(v) for v in result):
        raise ValueError('input does not match finite vector shape')
    return result
