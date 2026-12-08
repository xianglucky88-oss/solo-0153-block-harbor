def activation(name):
    if name == 'linear':
        return lambda row: row
    if name == 'relu':
        return lambda row: tuple(max(0.0,value) for value in row)
    raise ValueError('unknown activation')
