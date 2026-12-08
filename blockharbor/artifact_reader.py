class Reader:
    def __init__(self,blob):
        self._data = memoryview(blob)
        self._position = 0

    def read(self, layout):
        if self.remaining < layout.size:
            raise ValueError('truncated weight artifact')
        value = layout.unpack_from(self._data,self._position)
        self._position += layout.size
        return value

    @property
    def remaining(self):
        return len(self._data)-self._position
