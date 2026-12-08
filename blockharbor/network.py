from .activation import activation

class Network:
    def __init__(self, layers):
        planned = tuple((layer,activation(nonlinearity)) for layer,nonlinearity in layers)
        if not planned or any(left.weights.rows != right.weights.cols
                              for (left,_),(right,_) in zip(planned,planned[1:])):
            raise ValueError('network layer dimensions do not connect')
        self._steps = planned

    def run(self, examples):
        batch = examples
        for layer,transform in self._steps:
            batch = tuple(transform(row) for row in layer.run(batch))
        return batch
