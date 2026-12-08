from .dense import dense
from .partition import partition
from .prune import retain, threshold
from .sparse import Sparse
from .tile import Tile

def compress(matrix, geometry, limit=0):
    matrix = dense(matrix)
    limit = threshold(limit)
    stripes = tuple(tuple(Tile(j,values) for j,values in stripe if retain(values,limit))
                    for stripe in partition(matrix,geometry))
    return Sparse(len(matrix),len(matrix[0]),geometry,stripes)
