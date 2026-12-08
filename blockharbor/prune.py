from math import isfinite

def threshold(value):
    if not isfinite(value) or value < 0:
        raise ValueError('invalid pruning threshold')
    return value

def retain(values, limit):
    return any(abs(value)>limit for value in values)
