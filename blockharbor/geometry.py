from dataclasses import dataclass

@dataclass(frozen=True)
class Geometry:
    rows: int
    cols: int

    def __post_init__(self):
        if any(type(value) is not int or not 1 <= value <= 65535 for value in (self.rows,self.cols)):
            raise ValueError('tile dimensions must be 1..65535')

    def counts(self, rows, cols):
        return (rows+self.rows-1)//self.rows, (cols+self.cols-1)//self.cols

    def extents(self, rows, cols, i, j):
        return min(self.rows,rows-i*self.rows),min(self.cols,cols-j*self.cols)
